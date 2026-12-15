#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"

#include <algorithm>
#include <exception>
#include <utility>
#include <vector>

#include "srf_engine/qos.hpp"
#include "srf_point_cloud_reconstruction/cloud_io.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace srf_point_cloud_reconstruction {

PointCloudReconstructionNode::PointCloudReconstructionNode(srf_engine::Context& context, std::string name,
                                                           std::map<std::string, srf_engine::ParamValue> parameters)
    : Node(context, std::move(name), std::move(parameters)) {
  const auto positive = [](const double& v) { return v > 0.0; };
  voxel_size_ = declare_parameter<double>("voxel_size", 0.01, [](const double& v) { return v >= 0.002 && v <= 0.5; });
  truncation_ = declare_parameter<double>("truncation", 0.04, positive);
  max_weight_ = declare_parameter<double>("max_weight", 20.0, [](const double& v) { return v >= 1.0; });
  decay_half_life_ = declare_parameter<double>("decay_half_life", 0.0, [](const double& v) { return v >= 0.0; });
  depth_noise_ = declare_parameter<double>("depth_noise", 0.005, [](const double& v) { return v >= 0.0 && v < 0.1; });
  device_ = declare_parameter<std::string>("device", "auto", [](const std::string& v) {
    return v == "auto" || v == "cuda" || v == "gpu" || v == "mps" || v == "cpu";
  });
  max_range_m_ = declare_parameter<double>("max_range_m", 3.0, positive);
  integrate_period_ = declare_parameter<double>("integrate_period", 0.2, positive);
  const std::string cloud_topic = declare_parameter<std::string>("cloud_topic", "camera/depth/color/points");
  const std::string map_topic = declare_parameter<std::string>("map_topic", "map");
  const std::string objects_topic = declare_parameter<std::string>("objects_topic", "point_cloud_reconstruction/objects");
  const std::string surface_topic = declare_parameter<std::string>("surface_topic", "point_cloud_reconstruction/surface");
  map_frame_ = declare_parameter<std::string>("map_frame", "map");
  const std::string description_topic = declare_parameter<std::string>("description_topic", srf_engine::ROBOT_DESCRIPTION_TOPIC_NAME);
  package_path_ = declare_parameter<std::string>("package_path", "");
  self_filter_padding_ = declare_parameter<double>("self_filter_padding", 0.02, [](const double& v) { return v >= 0.0 && v < 0.5; });

  tf_listener_ = std::make_unique<srf_tf::TransformListener>(tf_buffer_, *this);
  objects_publisher_ = create_publisher<srf_engine::msgs::MapMarkers>(objects_topic);
  surface_publisher_ = create_publisher<srf_engine::msgs::PointCloud2>(surface_topic, srf_engine::QOS_SENSOR_DATA);
  map_subscription_ = subscribe<srf_engine::msgs::OccupancyGrid>(map_topic, [this](const srf_engine::msgs::OccupancyGrid& m) {
    auto mask = std::make_shared<const MapMask>(m, 0.05);  // 벽 둘레 5 cm 까지 (위치 추정 오차 · 벽 두께)
    std::lock_guard<std::mutex> lock(mutex_);
    map_mask_ = std::move(mask);
  }, srf_engine::QOS_LATCHED);
  description_subscription_ = subscribe<srf_engine::msgs::String>(description_topic, [this](const srf_engine::msgs::String& m) {
    try {
      std::string warnings;
      auto shapes = std::make_shared<const std::vector<BodyShape>>(body_shapes(srf_engine::parse_urdf(m.data), package_path_, warnings));
      if (!warnings.empty()) logger().warn("PointCloudReconstructionNode: 자기 몸: %s", warnings.c_str());
      logger().info("PointCloudReconstructionNode: 자기 몸 모양 %zu 개 (robot_description)", shapes->size());
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.body_shapes = shapes->size();
      body_ = std::move(shapes);
    } catch (const std::exception& e) {
      logger().warn("PointCloudReconstructionNode: robot_description: %s", e.what());
    }
  }, srf_engine::QOS_LATCHED);
  cloud_subscription_ = subscribe<srf_engine::msgs::PointCloud2>(
      cloud_topic, [this](const srf_engine::msgs::PointCloud2& m) { on_cloud(m); }, srf_engine::QOS_SENSOR_DATA);
  worker_ = std::thread([this] { integrate_loop(); });
  logger().info("PointCloudReconstructionNode: %s (+ map %s, tf %s) → %s · %s", cloud_topic.c_str(), map_topic.c_str(), map_frame_.c_str(),
                objects_topic.c_str(), surface_topic.c_str());
}

PointCloudReconstructionNode::~PointCloudReconstructionNode() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

PointCloudReconstructionNode::Stats PointCloudReconstructionNode::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

void PointCloudReconstructionNode::on_cloud(const srf_engine::msgs::PointCloud2& cloud) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const double stamp = cloud.header.stamp;
    if (last_integrated_ >= 0.0 && stamp >= last_integrated_ && stamp - last_integrated_ < integrate_period_.value()) return;
    last_integrated_ = stamp;
    pending_ = cloud;  // 일하는 스레드가 아직 앞 장을 쌓는 중이면 이것으로 바뀐다 (늦으면 건너뛴다)
  }
  cv_.notify_one();
}

void PointCloudReconstructionNode::integrate_loop() {
  std::optional<TsdfMap> map;
  std::vector<std::array<float, 3>> points;
  std::vector<std::array<std::uint8_t, 3>> colors;
  while (true) {
    srf_engine::msgs::PointCloud2 cloud;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] { return closing_ || pending_.has_value(); });
      if (closing_) return;
      cloud = std::move(*pending_);
      pending_.reset();
    }
    if (!read_cloud(cloud, points, colors)) continue;
    srf_engine::msgs::Transform map_from_camera;
    try {
      map_from_camera = tf_buffer_.lookup_transform(map_frame_, cloud.header.frame_id, cloud.header.stamp).transform;
    } catch (const std::exception&) {
      continue;  // 그 시각의 위치를 아직 모른다 (지도가 없거나 위치 추정 전)
    }
    std::size_t body_points = 0;
    if (const double padding = self_filter_padding_.value(); padding > 0.0) {  // 자기 몸 (팔 · 그리퍼 포함): 그 시각의 링크 자세에 모양을 놓고 안의 점을 버린다
      std::shared_ptr<const std::vector<BodyShape>> body;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        body = body_;
      }
      std::vector<std::pair<const BodyShape*, srf_engine::msgs::Transform>> placed;  // (모양, 클라우드 → 모양)
      if (body)
        for (const auto& shape : *body) try {
            const auto camera_from_link = tf_buffer_.lookup_transform(cloud.header.frame_id, shape.link, cloud.header.stamp).transform;
            placed.emplace_back(&shape, srf_engine::math::inverse(srf_engine::math::compose(camera_from_link, shape.link_from_shape)));
          } catch (const std::exception&) {  // 그 링크 TF 가 없다 — 그 모양은 못 뺀다
          }
      if (!placed.empty()) {
        std::size_t kept = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
          const srf_engine::msgs::Vector3 p{points[i][0], points[i][1], points[i][2]};
          const bool mine = std::any_of(placed.begin(), placed.end(), [&](const auto& s) { return inside(*s.first, srf_engine::math::apply(s.second, p), padding); });
          if (mine) continue;
          points[kept] = points[i], colors[kept] = colors[i], ++kept;
        }
        body_points = points.size() - kept;
        points.resize(kept), colors.resize(kept);
      }
    }
    TsdfOptions options;
    options.voxel_size = voxel_size_.value();
    options.truncation = truncation_.value();
    options.max_weight = max_weight_.value();
    options.decay_half_life = decay_half_life_.value();
    options.max_range = max_range_m_.value();
    options.device = device_.value();
    options.depth_noise = depth_noise_.value();
    if (!map || map->options().voxel_size != options.voxel_size || map->options().truncation != options.truncation ||
        map->options().max_weight != options.max_weight || map->options().decay_half_life != options.decay_half_life ||
        map->options().max_range != options.max_range || map->options().device != options.device ||
        map->options().depth_noise != options.depth_noise) {
      map.emplace(options);  // 값이 바뀌면 처음부터
      logger().info("PointCloudReconstructionNode: TSDF %s · voxel %.3f m · truncation %.3f m", map->backend_name().c_str(), options.voxel_size,
                    options.truncation);
    }
    map->integrate(points, colors, map_from_camera, cloud.header.stamp);

    const auto surface = map->surface();
    std::shared_ptr<const MapMask> mask;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      mask = map_mask_;
    }
    const auto boxes = find_object_boxes(surface.positions, {}, mask.get());  // 바닥 위 물체: 다시 만든 표면 전체에서 (지도에서 막힌 곳 제외)
    srf_engine::msgs::MapMarkers objects;
    objects.header = {cloud.header.stamp, map_frame_};
    for (std::size_t i = 0; i < boxes.size(); ++i) {
      const auto& b = boxes[i];
      srf_engine::msgs::MapMarker m;
      m.name = "object_" + std::to_string(i);
      m.kind = "object";
      m.frame_id = map_frame_;
      m.owner = name();
      box_pose(b, m.pose, m.scale);  // local x = 장축 · z = 짧은 축 (scale 도 그 순서)
      m.properties = {{"points", std::to_string(b.points)}};
      m.persistent = false;
      objects.markers.push_back(std::move(m));
    }
    objects_publisher_.publish(std::move(objects));
    surface_publisher_.publish(make_cloud(surface.positions, surface.colors, map_frame_, cloud.header.stamp));
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.device = map->backend_name();
    stats_.blocks = map->blocks();
    stats_.surface = surface.positions.size();
    stats_.objects = boxes.size();
    stats_.body_points = body_points;
    ++stats_.clouds;
  }
}

}  // namespace srf_point_cloud_reconstruction
