#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <utility>
#include <vector>

#include "srf_engine/qos.hpp"
#include "srf_point_cloud_reconstruction/cloud_io.hpp"
#include "srf_point_cloud_reconstruction/floor_fit.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"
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
  floor_fit_ = declare_parameter<bool>("floor_fit", false);
  depth_noise_ = declare_parameter<double>("depth_noise", 0.005, [](const double& v) { return v >= 0.0 && v < 0.1; });
  device_ = declare_parameter<std::string>("device", "auto", [](const std::string& v) {
    return v == "auto" || v == "cuda" || v == "gpu" || v == "mps" || v == "cpu";
  });
  max_range_m_ = declare_parameter<double>("max_range_m", 3.0, positive);
  integrate_period_ = declare_parameter<double>("integrate_period", 0.2, positive);
  mesher_ = declare_parameter<std::string>("mesher", "surface_nets", [](const std::string& v) { return make_surface_mesher(v) != nullptr; });
  smooth_ = declare_parameter<std::int64_t>("smooth", 10, [](const std::int64_t& v) { return v >= 0 && v <= 100; });
  smooth_lambda_ = declare_parameter<double>("smooth_lambda", 0.5, [](const double& v) { return v > 0.0 && v <= 1.0; });
  smooth_mu_ = declare_parameter<double>("smooth_mu", -0.53, [](const double& v) { return v < 0.0 && v >= -1.0; });
  const std::string cloud_topic = declare_parameter<std::string>("cloud_topic", "camera/depth/color/points", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string map_topic = declare_parameter<std::string>("map_topic", "map", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string objects_topic = declare_parameter<std::string>("objects_topic", "point_cloud_reconstruction/objects", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string surface_topic = declare_parameter<std::string>("surface_topic", "point_cloud_reconstruction/surface", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string floor_topic = declare_parameter<std::string>("floor_topic", "point_cloud_reconstruction/floor", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  map_frame_ = declare_parameter<std::string>("map_frame", "map", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string description_topic = declare_parameter<std::string>("description_topic", srf_engine::ROBOT_DESCRIPTION_TOPIC_NAME, srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  package_path_ = declare_parameter<std::string>("package_path", "", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  self_filter_padding_ = declare_parameter<double>("self_filter_padding", 0.02, [](const double& v) { return v >= 0.0 && v < 0.5; });

  // 토픽 · 프레임 · 경로는 켤 때 연결을 정해 읽기 전용 (ROS 2 read_only) — 나머지 (칸 · 다듬기 · 메시 방법 · 장치 …) 는 바꾸면 바로
  tf_listener_ = std::make_unique<srf_tf::TransformListener>(tf_buffer_, *this);
  objects_publisher_ = create_publisher<srf_engine::msgs::MapMarkers>(objects_topic);
  surface_publisher_ = create_publisher<srf_engine::msgs::PointCloud2>(surface_topic, srf_engine::QOS_SENSOR_DATA);
  floor_publisher_ = create_publisher<srf_engine::msgs::MapMarkers>(floor_topic);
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

void PointCloudReconstructionNode::reset() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    reset_ = true;
  }
  cv_.notify_one();  // 새 클라우드를 기다리지 않고 바로 비운다
}

void PointCloudReconstructionNode::set_mesh_listener(MeshListener listener) {
  std::lock_guard<std::mutex> lock(listener_mutex_);
  mesh_listener_ = std::move(listener);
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
  std::optional<srf_engine::msgs::Transform> floor_fix;  // 마지막으로 찾은 바닥 보정과 그 시각
  double floor_fix_at = -1.0;
  while (true) {
    srf_engine::msgs::PointCloud2 cloud;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] { return closing_ || reset_ || pending_.has_value(); });
      if (closing_) return;
      if (reset_) {  // 비우고 빈 표면 · 물체를 바로 낸다 (화면 · 형태 마커가 따라 지워진다). 다음 클라우드에 처음부터
        reset_ = false;
        map.reset();
        stats_.blocks = stats_.surface = stats_.objects = 0;
        lock.unlock();
        srf_engine::msgs::MapMarkers none;
        none.header = {0.0, map_frame_};
        objects_publisher_.publish(std::move(none));
        surface_publisher_.publish(make_cloud({}, {}, map_frame_, 0.0));
        {
          std::lock_guard<std::mutex> listener_lock(listener_mutex_);
          if (mesh_listener_) mesh_listener_(std::make_shared<const TsdfMesh>());
        }
        srf_engine::msgs::MapMarkers no_floor;
        no_floor.header = {0.0, map_frame_};
        floor_publisher_.publish(std::move(no_floor));
        logger().info("PointCloudReconstructionNode: 초기화 — 다시 만든 세계를 비웠다");
        continue;
      }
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
    static int floor_logs = 0;
    bool fit_found = false;
    double fit_dz = 0.0, fit_tilt = 0.0;
    if (floor_fit_.value()) {
      if (auto c = floor_correction(points, map_from_camera)) {
        floor_fix = c, floor_fix_at = cloud.header.stamp;
        const auto cam = srf_engine::math::apply(*c, map_from_camera.translation);
        fit_found = true;
        fit_dz = cam.z - map_from_camera.translation.z;
        fit_tilt = 2 * std::acos(std::min(1.0, std::abs(c->rotation.w))) * 180 / M_PI;
        if (++floor_logs % 25 == 1)  // 진단: 보정이 바닥을 어디로 옮기나
          logger().info("PointCloudReconstructionNode: 바닥 보정 카메라 높이 %.3f → %.3f m (%+.1f cm) · 기울기 %.1f°", map_from_camera.translation.z, cam.z,
                        (cam.z - map_from_camera.translation.z) * 100, 2 * std::acos(std::min(1.0, std::abs(c->rotation.w))) * 180 / M_PI);
      }
      // shortcut: 바닥이 안 보이는 장은 1 s 안의 마지막 보정을 그대로 쓴다 — 자세 오차가 빨리 바뀌면 장마다 따로 (바닥이 늘 보이게) 해야 한다
      if (floor_fix && cloud.header.stamp - floor_fix_at < 1.0) map_from_camera = srf_engine::math::compose(*floor_fix, map_from_camera);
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
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    auto t0 = Clock::now();
    map->integrate(points, colors, map_from_camera, cloud.header.stamp);
    const double integrate_ms = ms_since(t0);
    t0 = Clock::now();

    auto surface = map->surface();  // 다듬은 표면 하나로 바닥 · 물체 · surface 토픽 · 메시를 낸다
    smooth_surface(surface, options.voxel_size, static_cast<int>(smooth_.value()), smooth_lambda_.value(), smooth_mu_.value());
    std::shared_ptr<const MapMask> mask;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      mask = map_mask_;
    }
    const double surface_ms = ms_since(t0);
    t0 = Clock::now();
    FloorInfo floor;
    const ObjectBoxOptions box_options;
    const auto boxes = find_object_boxes(surface.positions, box_options, mask.get(), &floor);  // 바닥 위 물체: 다시 만든 표면 전체에서 (지도에서 막힌 곳 제외)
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
    srf_engine::msgs::MapMarkers floor_cells;  // 칸마다 바닥 높이 — 쓰는 쪽이 이어서 면으로 그린다
    floor_cells.header = {cloud.header.stamp, map_frame_};
    floor_cells.markers.reserve(floor.cells.size());
    for (const auto& cell : floor.cells) {
      srf_engine::msgs::MapMarker m;
      m.name = "floor_" + std::to_string(floor_cells.markers.size());
      m.kind = "floor";
      m.frame_id = map_frame_;
      m.owner = name();
      m.pose.position = {cell.x, cell.y, cell.z};
      m.scale = {floor.cell, floor.cell, 0.0};
      m.properties = {{"points", std::to_string(cell.points)}};
      m.persistent = false;
      floor_cells.markers.push_back(std::move(m));
    }
    floor_publisher_.publish(std::move(floor_cells));
    const double boxes_ms = ms_since(t0);
    t0 = Clock::now();
    std::optional<std::size_t> triangles;  // 이번 장에 메시를 냈으면 그 삼각형 수
    {
      std::lock_guard<std::mutex> lock(listener_mutex_);
      // 메시는 보여 주기만 한다 — 장마다 만들면 한 장 시간의 3/4 (지도 2000 블록에 390 ms) 이 들어 새 물체를 늦게 냈다 (2026-12-17) → 1 s 에 한 번
      if (mesh_listener_ && cloud.header.stamp - mesh_at_ >= 1.0) {
        mesh_at_ = cloud.header.stamp;
        auto built = map->mesh(*make_surface_mesher(mesher_.value()));
        smooth_mesh(built, static_cast<int>(smooth_.value()), smooth_lambda_.value(), smooth_mu_.value());
        auto mesh = std::make_shared<const TsdfMesh>(std::move(built));
        triangles = mesh->triangles.size();
        mesh_listener_(std::move(mesh));
      }
    }
    // 진단: 한 장에 드는 시간 (지도가 커지면 느려져 새 물체를 늦게 본다) — 50 장마다 평균
    static double sum[4] = {0, 0, 0, 0};
    static int timed = 0;
    const double took[4] = {integrate_ms, surface_ms, boxes_ms, ms_since(t0)};
    for (int i = 0; i < 4; ++i) sum[i] += took[i];
    if (++timed == 50) {
      logger().info("PointCloudReconstructionNode: 한 장 평균 %.0f ms — 쌓기 %.0f · 표면 %.0f · 물체 %.0f · 메시 %.0f (블록 %zu)", (sum[0] + sum[1] + sum[2] + sum[3]) / timed,
                    sum[0] / timed, sum[1] / timed, sum[2] / timed, sum[3] / timed, map->blocks());
      timed = 0, sum[0] = sum[1] = sum[2] = sum[3] = 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.device = map->backend_name();
    stats_.blocks = map->blocks();
    stats_.surface = surface.positions.size();
    stats_.objects = boxes.size();
    stats_.body_points = body_points;
    if (triangles) stats_.mesh_triangles = *triangles;
    stats_.floor_cells = floor.cells.size();
    stats_.floor_highest = floor.highest;
    stats_.floor_lowest = floor.lowest;
    stats_.floor_fit = floor_fit_.value();
    if (fit_found) stats_.floor_fit_dz = fit_dz, stats_.floor_fit_tilt_deg = fit_tilt;
    else if (stats_.floor_fit) ++stats_.floor_fit_misses;
    ++stats_.clouds;
  }
}

}  // namespace srf_point_cloud_reconstruction
