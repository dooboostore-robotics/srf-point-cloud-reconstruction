#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "fill_holes_parameter.hpp"
#include "srf_engine/math.hpp"
#include "srf_engine/qos.hpp"
#include "srf_engine/util/strings.hpp"
#include "srf_point_cloud_reconstruction/cloud_history.hpp"
#include "srf_point_cloud_reconstruction/cloud_io.hpp"
#include "srf_point_cloud_reconstruction/floor_fit.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace srf_point_cloud_reconstruction {

namespace {
// 블록의 겉모습: 자리 1 mm · 색 1/32 넘게 달라졌을 때만 다시 보낸다 (가중 평균이 조금씩 움직이는 것까지 보내면 거의 모든 블록이 나간다)
std::uint64_t looks(const srf_engine::msgs::nvblox_msgs::MeshBlock& block) {
  std::uint64_t hash = 14695981039346656037ULL;
  const auto mix = [&hash](std::int64_t v) { hash = (hash ^ static_cast<std::uint64_t>(v)) * 1099511628211ULL; };
  for (const auto& v : block.vertices) mix(std::lround(v.x * 1000.0F)), mix(std::lround(v.y * 1000.0F)), mix(std::lround(v.z * 1000.0F));
  for (const auto& c : block.colors) mix(std::lround(c.r * 32.0F)), mix(std::lround(c.g * 32.0F)), mix(std::lround(c.b * 32.0F)), mix(std::lround(c.a * 32.0F));
  for (const auto i : block.triangles) mix(i);
  return hash;
}

constexpr std::size_t kPendingClouds = 25;  // TSDF 에 쌓을 차례를 기다리는 장 (초당 5 장이면 5 초 치, 장마다 1 MB 아래), 넘치면 오래된 것을 버린다

// surface 토픽에서 불러온 지도의 점 (from 번째부터) 을 표시한다: rgb 의 맨 위 바이트 (안 쓰는 자리) = 1. 쓰는 쪽 (Viz) 이 불러온 것 · 지금 쌓은 것을 따로 켜고 끈다
// 카메라 여럿을 합친 구름 (vp_*, point_cloud_merge): 센서마다 (구름 ← 센서, 방향 격자) 로 나눠 따로 쌓는다 — TSDF 는 한 장을 카메라 광학 프레임 (z 앞) 의 방향 격자로 투영하고
//   광선을 그 원점에서 긋는다. 센서 자리를 원점, 그 센서 점들의 평균 방향을 z 로 한 가상 카메라 프레임으로 옮겨 넣는다 (화각 180° 아래면 점이 다 z > 0)
using Views = std::vector<std::pair<srf_engine::msgs::Transform, TsdfView>>;
Views split_views(const TsdfMap& map, const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>& colors,
                     const std::vector<std::array<float, 3>>& viewpoints, bool viewed) {
  if (!viewed) return {{srf_engine::math::kIdentity, map.view(points, colors)}};
  Views out;
  namespace math = srf_engine::math;
  std::map<std::array<float, 3>, std::vector<std::size_t>> views;
  for (std::size_t i = 0; i < points.size(); ++i) views[viewpoints[i]].push_back(i);
  std::vector<std::array<float, 3>> part;
  std::vector<std::array<std::uint8_t, 3>> part_colors;
  for (const auto& [vp, at] : views) {
    double dx = 0.0, dy = 0.0, dz = 0.0;
    for (const std::size_t i : at) {
      const double x = points[i][0] - vp[0], y = points[i][1] - vp[1], z = points[i][2] - vp[2], r = std::sqrt(x * x + y * y + z * z);
      if (r > 1e-6) dx += x / r, dy += y / r, dz += z / r;
    }
    const double n = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (n < 1e-9) continue;
    dx /= n, dy /= n, dz /= n;
    const double axis_norm = std::hypot(dx, dy);  // z × d = (-dy, dx, 0)
    srf_engine::msgs::Transform cloud_from_view;
    cloud_from_view.translation = {vp[0], vp[1], vp[2]};
    cloud_from_view.rotation = axis_norm < 1e-9 ? (dz > 0.0 ? srf_engine::msgs::Quaternion{0.0, 0.0, 0.0, 1.0} : math::from_axis_angle({1.0, 0.0, 0.0}, M_PI))
                                                : math::from_axis_angle({-dy / axis_norm, dx / axis_norm, 0.0}, std::acos(std::clamp(dz, -1.0, 1.0)));
    const auto view_from_cloud = math::inverse(cloud_from_view);
    part.clear(), part_colors.clear();
    for (const std::size_t i : at) {
      const auto q = math::apply(view_from_cloud, srf_engine::msgs::Vector3{points[i][0], points[i][1], points[i][2]});
      part.push_back({static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z)});
      part_colors.push_back(colors[i]);
    }
    out.emplace_back(cloud_from_view, map.view(part, part_colors));
  }
  return out;
}

srf_engine::msgs::PointCloud2 mark_loaded(srf_engine::msgs::PointCloud2 cloud, std::size_t from) {
  for (std::size_t at = from * cloud.point_step + 15; at < cloud.data.size(); at += cloud.point_step) cloud.data[at] = 1;
  return cloud;
}
}  // namespace

PointCloudReconstructionNode::PointCloudReconstructionNode(srf_engine::Context& context, std::string name,
                                                           std::map<std::string, srf_engine::ParamValue> parameters)
    : Node(context, std::move(name), std::move(parameters)) {
  const auto positive = [](const double& v) { return v > 0.0; };
  odom_frame_ = declare_parameter<std::string>("odom_frame", std::string("odom"));
  odom_timeout_ = declare_parameter<double>("odom_timeout", 0.1, [](const double& v) { return v >= 0.0 && v <= 1.0; });
  voxel_size_ = declare_parameter<double>("voxel_size", 0.01, [](const double& v) { return v >= 0.002 && v <= 0.5; });
  truncation_ = declare_parameter<double>("truncation", 0.04, positive);
  max_weight_ = declare_parameter<double>("max_weight", 20.0, [](const double& v) { return v >= 1.0; });
  decay_half_life_ = declare_parameter<double>("decay_half_life", 0.0, [](const double& v) { return v >= 0.0; });
  floor_fit_ = declare_parameter<bool>("floor_fit", false);
  min_weight_ = declare_parameter<double>("min_weight", 0.2, positive);
  min_view_angle_deg_ = declare_parameter<double>("min_view_angle_deg", 10.0, [](const double& v) { return v >= 0.0 && v < 45.0; });
  weight_by_range_ = declare_parameter<bool>("weight_by_range", true);
  depth_noise_ = declare_parameter<double>("depth_noise", 0.005, [](const double& v) { return v >= 0.0 && v < 0.1; });
  device_ = declare_parameter<std::string>("device", "auto", [](const std::string& v) {
    return v == "auto" || v == "cuda" || v == "gpu" || v == "mps" || v == "cpu";
  });
  max_range_m_ = declare_parameter<double>("max_range_m", 3.0, positive);
  clear_range_m_ = declare_parameter<double>("clear_range_m", 0.0, [](const double& v) { return v >= 0.0; });
  occluded_clear_m_ = declare_parameter<double>("occluded_clear_m", 0.0, [](const double& v) { return v >= 0.0; });
  clear_miss_range_m_ = declare_parameter<double>("clear_miss_range_m", 0.0, [](const double& v) { return v >= 0.0; });
  clear_miss_min_deg_ = declare_parameter<double>("clear_miss_min_deg", -15.0);
  clear_miss_max_deg_ = declare_parameter<double>("clear_miss_max_deg", 15.0);
  clear_miss_ring_deg_ = declare_parameter<double>("clear_miss_ring_deg", 2.0, [](const double& v) { return v > 0.0; });
  integrate_period_ = declare_parameter<double>("integrate_period", 0.2, positive);
  mesher_ = declare_parameter<std::string>("mesher", "surface_nets", [](const std::string& v) { return make_surface_mesher(v) != nullptr; });
  fill_holes_ = declare_fill_holes([this](auto check) { return declare_parameter<std::string>("fill_holes", "none", check); });
  declare_parameter<std::string>("fill_holes_initial", fill_holes_.value(), srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});  // 켤 때의 값 (설정 파일): 화면이 본래 값을 보인다
  enable_reintegration_ = declare_parameter<bool>("enable_reintegration", true);
  reintegration_memory_mb_ = declare_parameter<double>("reintegration_memory_mb", 500.0, positive);
  base_frame_ = declare_parameter<std::string>("base_frame", std::string("base_footprint"));
  smooth_ = declare_parameter<std::int64_t>("smooth", 10, [](const std::int64_t& v) { return v >= 0 && v <= 100; });
  smooth_lambda_ = declare_parameter<double>("smooth_lambda", 0.5, [](const double& v) { return v > 0.0 && v <= 1.0; });
  smooth_mu_ = declare_parameter<double>("smooth_mu", -0.53, [](const double& v) { return v < 0.0 && v >= -1.0; });
  const std::string cloud_topic = declare_parameter<std::string>("cloud_topic", "camera/depth/color/points", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string map_topic = declare_parameter<std::string>("map_topic", "map", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string objects_topic = declare_parameter<std::string>("objects_topic", "point_cloud_reconstruction/objects", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string surface_topic = declare_parameter<std::string>("surface_topic", srf_engine::MAP_SURFACE_TOPIC_NAME, srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string mesh_topic = declare_parameter<std::string>("mesh_topic", "point_cloud_reconstruction/mesh", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string points_topic = declare_parameter<std::string>("points_topic", srf_engine::POINTS_TOPIC_NAME, srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string loaded_surface_topic = declare_parameter<std::string>("loaded_surface_topic", srf_engine::MAP_SURFACE_LOADED_TOPIC_NAME, srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string slam_status_topic = declare_parameter<std::string>("slam_status_topic", "", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string map_path_topic = declare_parameter<std::string>("map_path_topic", srf_engine::MAP_PATH_TOPIC_NAME, srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string clear_cloud_topic = declare_parameter<std::string>("clear_cloud_topic", "", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string floor_topic = declare_parameter<std::string>("floor_topic", "point_cloud_reconstruction/floor", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  map_frame_ = declare_parameter<std::string>("map_frame", "map", srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  const std::string description_topic = declare_parameter<std::string>("description_topic", srf_engine::ROBOT_DESCRIPTION_TOPIC_NAME, srf_engine::msgs::rcl_interfaces::ParameterDescriptor{.read_only = true});
  self_filter_padding_ = declare_parameter<double>("self_filter_padding", 0.02, [](const double& v) { return v >= 0.0 && v < 0.5; });

  // 토픽 · 프레임 · 경로는 켤 때 연결을 정해 읽기 전용 (ROS 2 read_only) — 나머지 (칸 · 다듬기 · 메시 방법 · 장치 …) 는 바꾸면 바로
  tf_listener_ = std::make_unique<srf_tf::TransformListener>(tf_buffer_, *this);
  switch_topic(mesh_topic, {.parameter = "enable_mesh"});
  switch_topic(objects_topic, {.parameter = "enable_objects"});
  switch_topic(floor_topic, {.parameter = "enable_floor"});
  objects_publisher_ = create_publisher<srf_engine::msgs::MapMarkers>(objects_topic);
  surface_publisher_ = create_publisher<srf_engine::msgs::PointCloud2>(surface_topic, srf_engine::QOS_LATCHED);  // 지도라서: 늦게 붙은 화면도 마지막 것을 받는다 (map 과 같다)
  points_publisher_ = create_publisher<srf_engine::msgs::PointCloud2>(points_topic, srf_engine::QOS_SENSOR_DATA);
  floor_publisher_ = create_publisher<srf_engine::msgs::MapMarkers>(floor_topic);
  mesh_publisher_ = create_publisher<srf_engine::msgs::nvblox_msgs::Mesh>(mesh_topic, srf_engine::QOS_KEEP_ALL);  // 바뀐 블록만 가니 하나도 빠지면 안 된다 (구독하는 쪽도 그렇게)
  map_subscription_ = subscribe<srf_engine::msgs::OccupancyGrid>(map_topic, [this](const srf_engine::msgs::OccupancyGrid& m) {
    auto mask = std::make_shared<const MapMask>(m, 0.05);  // 벽 둘레 5 cm 까지 (위치 추정 오차 · 벽 두께)
    std::lock_guard<std::mutex> lock(mutex_);
    map_mask_ = std::move(mask);
  }, srf_engine::QOS_LATCHED);
  description_subscription_ = subscribe<srf_engine::msgs::String>(description_topic, [this](const srf_engine::msgs::String& m) {
    try {
      std::string warnings;
      auto shapes = std::make_shared<const std::vector<BodyShape>>(body_shapes(srf_engine::parse_urdf(m.data), this->context().packages(), warnings));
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
  if (!loaded_surface_topic.empty()) {
    loaded_surface_subscription_ = subscribe<srf_engine::msgs::PointCloud2>(loaded_surface_topic, [this](const srf_engine::msgs::PointCloud2& m) {
      auto loaded = std::make_shared<TsdfSurface>();
      if (!read_cloud(m, loaded->positions, loaded->colors)) return;
      if (loaded->positions.empty()) {
        logger().info("PointCloudReconstructionNode: 불러온 3D 지도가 없다 (unload · 새 탐사) — 쌓던 것을 비운다");
      } else {
        logger().info("PointCloudReconstructionNode: 불러온 3D 지도 %zu 점 — 쌓던 것을 비우고 바탕으로 깐다", loaded->positions.size());
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        loaded_surface_ = loaded->positions.empty() ? nullptr : std::move(loaded);
      }
      reset();  // 지도가 바뀌었다 (load · unload · 새 탐사): 앞 지도에서 쌓은 것은 자리가 맞지 않는다
    }, srf_engine::QOS_LATCHED);
  }
  if (!slam_status_topic.empty()) {
    slam_status_subscription_ = subscribe<srf_engine::msgs::String>(slam_status_topic, [this](const srf_engine::msgs::String& m) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (m.data == slam_mode_) return;
        slam_mode_ = m.data;
        if (m.data == "idle") pending_.reset(), pending_tsdf_.clear();
      }
      logger().info("PointCloudReconstructionNode: SLAM %s — 쌓던 것을 비운다%s", m.data.c_str(), m.data == "idle" ? " (멈춘 동안 쌓지 않는다)" : "");
      reset();  // 멈춤 · 새 탐사 · 위치 추정: 앞에서 쌓은 것은 이제 맞는 지도가 아니다
    }, srf_engine::QOS_LATCHED);
  }
  if (!map_path_topic.empty()) {
    map_path_subscription_ = subscribe<srf_engine::msgs::Path>(map_path_topic, [this](const srf_engine::msgs::Path& m) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enable_reintegration_.value()) return;
        stats_.reintegrating = stats_.reintegrating || !m.poses.empty();
        pending_path_ = m;  // 앞의 것이 남아 있으면 이것으로 (늘 전부 담겨 온다)
      }
      cv_.notify_all();
    }, srf_engine::QOS_LATCHED);
  }
  if (!clear_cloud_topic.empty()) {
    clear_subscription_ = subscribe<srf_engine::msgs::PointCloud2>(clear_cloud_topic, [this](const srf_engine::msgs::PointCloud2& m) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (slam_mode_ == "idle") return;
        if (last_cleared_ >= 0.0 && m.header.stamp >= last_cleared_ && m.header.stamp - last_cleared_ < integrate_period_.value()) return;
        last_cleared_ = m.header.stamp;
        pending_clear_ = m;
      }
      cv_.notify_all();
    }, srf_engine::QOS_SENSOR_DATA);
  }
  create_service<srf_engine::msgs::TriggerRequest, srf_engine::msgs::TriggerResponse>(this->name() + "/reset", [this](const srf_engine::msgs::TriggerRequest&) {
    reset();
    return srf_engine::msgs::TriggerResponse{true, "3D 지도를 비웠다"};
  });
  // 지금까지 낸 메시 전체. 늦게 붙었거나 빠진 것이 있는 화면이 부른다: 부른 쪽만 받는다. 아직 낸 것이 없으면 빈 메시 — 곧 토픽으로 온다
  create_service<srf_engine::msgs::Empty, srf_engine::msgs::nvblox_msgs::Mesh>(this->name() + "/get_mesh", [this](const srf_engine::msgs::Empty&) {
    srf_engine::msgs::nvblox_msgs::Mesh whole;
    std::lock_guard<std::mutex> lock(shown_mutex_);
    whole.header = shown_.header, whole.block_size_m = shown_.block_size_m, whole.clear = true, whole.seq = shown_.seq;
    for (const auto& [at, block] : shown_.blocks) whole.block_indices.push_back({at[0], at[1], at[2]}), whole.blocks.push_back(block.mesh);
    return whole;
  });
  create_timer(1.0, [this] { publish_status(); });
  points_worker_ = std::thread([this] { points_loop(); });
  worker_ = std::thread([this] { integrate_loop(); });
  mesh_worker_ = std::thread([this] { mesh_loop(); });
  logger().info("PointCloudReconstructionNode: %s (+ map %s, tf %s) → %s · %s", cloud_topic.c_str(), map_topic.c_str(), map_frame_.c_str(),
                objects_topic.c_str(), surface_topic.c_str());
}

PointCloudReconstructionNode::~PointCloudReconstructionNode() {
  shutdown();  // 구독 · 타이머 콜백이 아래에서 지우는 멤버를 더 만지지 못하게 (Node::~Node 는 멤버가 사라진 뒤에야 끊는다)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
  }
  cv_.notify_all();
  if (points_worker_.joinable()) points_worker_.join();
  if (worker_.joinable()) worker_.join();
  if (mesh_worker_.joinable()) mesh_worker_.join();  // 만들던 메시는 마저 만든다 (full 이면 몇 초)
}

void PointCloudReconstructionNode::reset() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    reset_ = true;
    pending_tsdf_.clear();  // 비우기 전에 본 장은 새 지도에 넣지 않는다
  }
  cv_.notify_all();  // 새 클라우드를 기다리지 않고 바로 비운다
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
    if (slam_mode_ == "idle") return;  // SLAM 이 멈췄다 (slam_status_topic): 지도 좌표가 없으니 쌓지 않는다
    const double stamp = cloud.header.stamp;
    if (last_integrated_ >= 0.0 && stamp >= last_integrated_ && stamp - last_integrated_ < integrate_period_.value()) return;
    last_integrated_ = stamp;
    stats_.points_skipped += pending_.has_value();
    pending_ = cloud;  // points_worker_ 가 아직 앞 장을 내는 중이면 이것으로 바뀐다 (늦으면 건너뛴다)
  }
  cv_.notify_all();
}

bool PointCloudReconstructionNode::wait_points(double seconds) {
  std::unique_lock<std::mutex> lock(mutex_);
  return cv_.wait_for(lock, std::chrono::duration<double>(seconds), [this] { return !pending_ && !points_busy_; });
}

void PointCloudReconstructionNode::publish_status() {
  if (!publishes(srf_engine::DIAGNOSTICS_TOPIC_NAME)) return;
  srf_engine::msgs::DiagnosticStatus status;
  const auto number = [](double v) { return srf_engine::strings::fixed(v, 1); };
  status.name = name() + ": cloud";
  status.hardware_id = context().name();
  const Stats now_stats = stats();
  status.level = now_stats.points_skipped > reported_skips_ ? 1 : 0;
  status.message = status.level == 0 ? "ok" : "too slow: some clouds were not published on points";
  reported_skips_ = now_stats.points_skipped;
  status.values = {{"points_skipped", std::to_string(now_stats.points_skipped)}, {"tsdf_clouds", std::to_string(now_stats.clouds)}, {"tsdf_skipped", std::to_string(now_stats.tsdf_skipped)},
                   {"device", now_stats.device}, {"blocks", std::to_string(now_stats.blocks)}, {"surface", std::to_string(now_stats.surface)}, {"integrate_ms", number(now_stats.integrate_ms)}, {"surface_ms", number(now_stats.surface_ms)},
                   {"history_shots", std::to_string(now_stats.history_shots)}, {"history_mb", number(static_cast<double>(now_stats.history_bytes) * 1e-6)}, {"reintegrating", now_stats.reintegrating ? "true" : "false"}, {"reintegrations", std::to_string(now_stats.reintegrations)}, {"reintegration_s", number(now_stats.reintegration_s)},
                   {"mesh_busy", now_stats.mesh_busy ? "true" : "false"}, {"mesh_stamp", srf_engine::strings::fixed(now_stats.mesh_stamp, 3)}, {"mesh_ms", number(now_stats.mesh_ms)}, {"mesh_triangles", std::to_string(now_stats.mesh_triangles)},
                   {"mesh_filled_triangles", std::to_string(now_stats.mesh_filled_triangles)}};
  srf_engine::msgs::DiagnosticArray array;
  array.header.stamp = now();
  array.status.push_back(std::move(status));
  const bool fine = now_stats.trouble.empty();
  array.status.push_back({static_cast<std::int8_t>(fine ? 0 : 1), name() + ": 3D map", fine ? "ok" : now_stats.trouble, context().name(), {{"device", now_stats.device}}});  // 화면의 3D 지도에 보인다 (srf-map)
  publish(srf_engine::DIAGNOSTICS_TOPIC_NAME, std::move(array));
}

// 360° 클라우드 (3D 라이다) 로 비우기만: 정육면체 여섯 면 (앞 · 뒤 · 왼 · 오른 · 위 · 아래, 90° 씩) 을 각각 카메라처럼 (z 앞) 넣는다
void PointCloudReconstructionNode::clear_with(const srf_engine::msgs::PointCloud2& cloud, TsdfMap& map) {
  std::vector<std::array<float, 3>> points;
  std::vector<std::array<std::uint8_t, 3>> colors;
  if (!read_cloud(cloud, points, colors)) return;
  srf_engine::msgs::Transform map_from_sensor;
  try {
    map_from_sensor = tf_buffer_.lookup_transform(map_frame_, cloud.header.frame_id, cloud.header.stamp).transform;
  } catch (const std::exception& error) {
    static int tf_fails = 0;
    if (++tf_fails % 25 == 1) logger().warn("PointCloudReconstructionNode: 비우기 장 TF 없음 (%s): %s", cloud.header.frame_id.c_str(), error.what());
    return;
  }
  if (const double miss = clear_miss_range_m_.value(); miss > 0.0)
    add_lidar_misses(points, miss, clear_miss_min_deg_.value(), clear_miss_max_deg_.value(), clear_miss_ring_deg_.value());  // 아무것도 안 맞은 방향 (하늘 · 먼 바닥) 도 비운다
  map.clear_360(points, map_from_sensor, cloud.header.stamp);
}

// 자기 몸을 뺀 points 를 낸다. TSDF (표면 뽑기가 방이 커지면 한 장에 1 초) 와 한 스레드였을 때는 cartographer 가 초당 5 장 대신 1 장만 받아 loop 를 놓쳤다 (2026-12-22)
void PointCloudReconstructionNode::points_loop() {
  std::vector<std::array<float, 3>> points;
  std::vector<std::array<std::uint8_t, 3>> colors;
  while (true) {
    srf_engine::msgs::PointCloud2 cloud;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] { return closing_ || pending_.has_value(); });
      if (closing_) return;
      cloud = std::move(*pending_);
      pending_.reset();
      points_busy_ = true;
    }
    if (!read_cloud(cloud, points, colors)) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        points_busy_ = false;
      }
      cv_.notify_all();
      continue;
    }
    std::vector<std::array<float, 3>> viewpoints;  // 카메라 여럿을 합친 구름이면 점마다 센서 자리 (없으면 클라우드 원점이 센서)
    const bool viewed = srf_engine::read_viewpoints(cloud, viewpoints);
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
          points[kept] = points[i], colors[kept] = colors[i];
          if (viewed) viewpoints[kept] = viewpoints[i];
          ++kept;
        }
        body_points = points.size() - kept;
        points.resize(kept), colors.resize(kept);
        if (viewed) viewpoints.resize(kept);
      }
    }
    // 자기 몸을 뺀 이번 장 (센서 좌표 그대로) — 위치 추정 (cartographer) 이 지도에 대 본다. 쌓은 지도 (surface) 와 달리 내 위치 추정이 안 섞였다.
    // 지도 위치를 찾기 전에 낸다: 라이다가 없으면 위치 추정이 이 점을 기다린다 (서로 기다리면 아무도 못 시작한다)
    auto own = make_cloud(points, colors, cloud.header.frame_id, cloud.header.stamp);
    if (viewed) srf_engine::add_viewpoints(own, viewpoints);  // cartographer 가 센서마다 빈 칸 광선을 긋는다
    // 그 시각의 odom 자세가 나온 뒤에 낸다: 먼저 내면 cartographer 가 직전 자세로 그려, 도는 동안 지도가 몇 도씩 번진다. odom 이 없으면 기다린 뒤 그대로 낸다
    if (const double wait = odom_timeout_.value(); wait > 0.0) (void)tf_buffer_.can_transform(odom_frame_.value(), cloud.header.frame_id, cloud.header.stamp, wait);
    points_publisher_.publish(own);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      points_busy_ = false;
      stats_.body_points = body_points;
      if (slam_mode_ != "idle") {
        pending_tsdf_.push_back(std::move(own));
        if (pending_tsdf_.size() > kPendingClouds) pending_tsdf_.pop_front(), ++stats_.tsdf_skipped;
      }
    }
    cv_.notify_all();
  }
}

// 쌓은 것의 표면 하나로 바닥 · 물체 · surface 토픽 · 메시를 낸다. 걸린 시간 (s)
double PointCloudReconstructionNode::publish_surface(const TsdfMap& map, double stamp, double integrate_ms) {
  using Clock = std::chrono::steady_clock;
  const auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
  auto t0 = Clock::now();
  const auto surface = surface_cache_.update(map, static_cast<int>(smooth_.value()), smooth_lambda_.value(), smooth_mu_.value());  // 다듬은 표면 하나로 바닥 · 물체 · surface 토픽을 낸다
  if (map.lost()) return 0.0;  // 장치가 죽어 빈 것이 왔다: 화면은 마지막 것을 그대로 두고, integrate_loop 이 다시 쌓는다
  std::shared_ptr<const MapMask> mask;
  std::shared_ptr<const TsdfSurface> loaded;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    mask = map_mask_;
    loaded = loaded_surface_;
  }
  const double surface_ms = ms_since(t0);
  t0 = Clock::now();
  FloorInfo floor;
  const ObjectBoxOptions box_options;
  std::vector<ObjectBox> boxes;
  if (publishes(objects_publisher_.topic()) || publishes(floor_publisher_.topic())) boxes = find_object_boxes(surface.positions, box_options, mask.get(), &floor);  // 둘 다 껐으면 찾지도 않는다. 바닥 위 물체: 다시 만든 표면 전체에서 (지도에서 막힌 곳 제외)
  srf_engine::msgs::MapMarkers objects;
  objects.header = {stamp, map_frame_};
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
  if (loaded) {  // 3D 지도 = 불러온 바탕 + 새로 쌓은 것 (바닥 · 물체 · 통계 · 메시는 새로 쌓은 것으로만)
    TsdfSurface whole = surface;
    append_uncovered(whole, *loaded, map.options().voxel_size);
    surface_publisher_.publish(mark_loaded(make_cloud(whole.positions, whole.colors, map_frame_, stamp), surface.positions.size()));  // append_uncovered 는 뒤에 붙인다
  } else {
    surface_publisher_.publish(make_cloud(surface.positions, surface.colors, map_frame_, stamp));
  }
  srf_engine::msgs::MapMarkers floor_cells;  // 칸마다 바닥 높이 — 쓰는 쪽이 이어서 면으로 그린다
  floor_cells.header = {stamp, map_frame_};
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
  request_mesh(map, stamp);
  // 진단: 한 장에 드는 시간 (지도가 커지면 느려져 새 물체를 늦게 본다) — 50 장마다 평균
  static double sum[4] = {0, 0, 0, 0};
  static int timed = 0;
  const double took[4] = {integrate_ms, surface_ms, boxes_ms, ms_since(t0)};  // 메시: 칸을 넘기기까지 (만드는 것은 mesh_loop)
  for (int i = 0; i < 4; ++i) sum[i] += took[i];
  if (++timed == 50) {
    logger().info("PointCloudReconstructionNode: 표면을 낸 장 평균 %.0f ms — 쌓기 %.0f · 표면 %.0f · 물체 %.0f · 메시 %.0f (블록 %zu)", (sum[0] + sum[1] + sum[2] + sum[3]) / timed,
                  sum[0] / timed, sum[1] / timed, sum[2] / timed, sum[3] / timed, map.blocks());
    timed = 0, sum[0] = sum[1] = sum[2] = sum[3] = 0;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  stats_.device = map.backend_name();
  stats_.blocks = map.blocks();
  stats_.surface = surface.positions.size();
  stats_.objects = boxes.size();
  stats_.floor_cells = floor.cells.size();
  stats_.floor_highest = floor.highest;
  stats_.floor_lowest = floor.lowest;
  stats_.surface_ms = surface_ms + boxes_ms + took[3];
  return (surface_ms + boxes_ms + took[3]) / 1000.0;
}

// 메시를 받는 쪽이 있나: 같은 프로세스의 리스너, 또는 켜져 있고 구독한 쪽이 있는 토픽
bool PointCloudReconstructionNode::mesh_wanted() {
  {
    std::lock_guard<std::mutex> lock(listener_mutex_);
    if (mesh_listener_) return true;
  }
  return mesh_subscribed();
}

bool PointCloudReconstructionNode::mesh_subscribed() { return publishes(mesh_publisher_.topic()) && mesh_publisher_.get_subscription_count() > 0; }

// 새 구름이 없어도 메시를 다시 낼 까닭이 있나
bool PointCloudReconstructionNode::mesh_due() {
  return mesh_wanted() && (fill_holes_.value() != mesh_fill_text_ || (!mesh_published_ && mesh_subscribed()));
}

// 지금 칸을 떠서 mesh_loop 에 넘긴다 (앞의 것을 아직 만들고 있으면 이번은 거른다). 1 초에 한 번까지
void PointCloudReconstructionNode::request_mesh(const TsdfMap& map, double stamp) {
  if (stamp - mesh_at_ < 1.0) return;
  if (!mesh_wanted()) {
    mesh_published_ = false, mesh_revision_ = 0;  // 다시 붙으면 전체부터
    std::lock_guard<std::mutex> lock(shown_mutex_);
    shown_.blocks.clear();
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stats_.mesh_busy) return;
  }
  MeshJob job;
  mesh_fill_text_ = fill_holes_.value();
  job.stamp = stamp, job.fill = fill_holes_diameter(mesh_fill_text_).value_or(0.0);
  job.smooth = static_cast<int>(smooth_.value()), job.lambda = smooth_lambda_.value(), job.mu = smooth_mu_.value(), job.mesher = mesher_.value();
  job.publish = mesh_subscribed();
  job.clear = job.publish && !mesh_published_;
  mesh_published_ = job.publish;
  bool listener = false;
  {
    std::lock_guard<std::mutex> lock(listener_mutex_);
    listener = static_cast<bool>(mesh_listener_);  // 리스너는 늘 전체를 받는다
  }
  const std::string look = mesh_fill_text_ + " " + job.mesher + " " + std::to_string(job.smooth) + " " + std::to_string(job.lambda) + " " + std::to_string(job.mu);
  if (listener || job.clear || mesh_revision_ == 0 || std::isinf(job.fill) || look != mesh_look_) {  // full 은 멀리 떨어진 곳까지 이어진 답이라 나눠 만들 수 없다
    job.voxels = map.voxels();
    if (std::isinf(job.fill)) job.space = map.free_space();
  } else {
    const auto changed = map.changed_since(mesh_revision_);
    job.redo = dilate(changed, kRedoRings);
    job.voxels = map.voxels(dilate(changed, kContextRings));
  }
  if (map.lost()) {  // 다음에 전체부터
    mesh_published_ = false, mesh_revision_ = 0;
    return;
  }
  mesh_revision_ = map.revision(), mesh_look_ = look;
  mesh_at_ = stamp;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    mesh_job_ = std::move(job), stats_.mesh_busy = true;
  }
  cv_.notify_all();
}

// 메시 만들기 · 내기: 구멍을 다 채우면 (full) 한 번에 10 초쯤 걸려, 쌓기 · 표면과 따로 돈다
void PointCloudReconstructionNode::mesh_loop() {
  using srf_engine::msgs::nvblox_msgs::Mesh;
  while (true) {
    MeshJob job;
    bool clear = false;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] { return closing_ || mesh_job_.has_value() || mesh_clear_; });
      if (closing_) return;
      clear = std::exchange(mesh_clear_, false);
      if (mesh_job_) job = std::move(*mesh_job_), mesh_job_.reset();
    }
    const auto start = std::chrono::steady_clock::now();
    TsdfMesh built;
    if (!job.voxels.blocks.empty()) {
      if (job.space) {
        built = closed_mesh(job.voxels, *job.space, job.smooth, job.lambda, job.mu);
      } else {
        built = make_surface_mesher(job.mesher)->extract(job.voxels);
        smooth_mesh(built, job.smooth, job.lambda, job.mu);
        fill_holes(built, std::isinf(job.fill) ? 0.0 : job.fill);  // 보여 주는 메시에만: 표면 · 물체 · 바닥에는 덮은 면이 없다
      }
    }
    double filled_area = 0.0;
    for (std::size_t i = built.triangles.size() - built.filled; i < built.triangles.size(); ++i) {
      const auto& a = built.positions[built.triangles[i][0]];
      const auto& b = built.positions[built.triangles[i][1]];
      const auto& c = built.positions[built.triangles[i][2]];
      const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      filled_area += std::hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2.0;
    }
    std::size_t triangles = built.triangles.size(), filled = built.filled;
    Mesh changes;  // 바뀐 블록 · 없어진 블록 (빈 것)
    changes.clear = clear || job.clear;
    if (!job.publish && !clear) {
      std::lock_guard<std::mutex> lock(shown_mutex_);
      shown_.blocks.clear();
    } else {
      const float block = static_cast<float>(TsdfVoxels::kBlock) * std::max(0.01F, job.voxels.voxel_size);
      Mesh whole = srf_engine::msgs::nvblox_msgs::make_mesh(built.positions, built.normals, built.colors, built.triangles, built.filled, block, map_frame_, job.stamp);
      const std::set<std::array<std::int32_t, 3>> redo(job.redo.begin(), job.redo.end());  // 비었으면 전체를 새로 만들었다
      std::set<std::array<std::int32_t, 3>> now;
      changes.header = whole.header, changes.block_size_m = block;
      std::lock_guard<std::mutex> lock(shown_mutex_);
      if (changes.clear) shown_.blocks.clear();
      for (std::size_t b = 0; b < whole.blocks.size(); ++b) {
        const auto& index = whole.block_indices[b];
        const std::array<std::int32_t, 3> key{index.x, index.y, index.z};
        if (!redo.empty() && redo.count(key) == 0) continue;  // 답을 위해 넣기만 한 둘레
        now.insert(key);
        auto& mesh = whole.blocks[b];
        const auto look = looks(mesh);
        const auto old = shown_.blocks.find(key);
        if (old != shown_.blocks.end() && old->second.look == look) continue;
        std::size_t covered = 0;
        for (std::size_t i = 0; i < mesh.triangles.size(); i += 3) covered += mesh.colors[static_cast<std::size_t>(mesh.triangles[i])].a < 0.75F;
        changes.block_indices.push_back(index), changes.blocks.push_back(mesh);
        shown_.blocks.insert_or_assign(key, ShownMesh::Block{std::move(mesh), look, covered});
      }
      std::erase_if(shown_.blocks, [&](const auto& entry) {
        const auto& key = entry.first;
        if ((!redo.empty() && redo.count(key) == 0) || now.count(key) != 0) return false;
        changes.block_indices.push_back({key[0], key[1], key[2]}), changes.blocks.emplace_back();
        return true;
      });
      shown_.header = changes.header, shown_.block_size_m = block;
      if (changes.clear || !changes.blocks.empty()) changes.seq = ++shown_.seq;
      triangles = filled = 0;
      for (const auto& [key, one] : shown_.blocks) triangles += one.mesh.triangles.size() / 3, filled += one.filled;
    }
    {  // 내기 전에 적는다: 메시를 받은 쪽이 바로 물어도 그 메시의 수다
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.mesh_triangles = triangles, stats_.mesh_filled_triangles = filled, stats_.mesh_filled_area = filled_area;
      stats_.mesh_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), stats_.mesh_stamp = job.stamp;
    }
    if (changes.seq != 0) mesh_publisher_.publish(std::move(changes));
    {
      std::lock_guard<std::mutex> lock(listener_mutex_);
      if (mesh_listener_) mesh_listener_(std::make_shared<const TsdfMesh>(std::move(built)));
    }
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.mesh_busy = mesh_job_.has_value();
  }
}

void PointCloudReconstructionNode::integrate_loop() {
  constexpr double kPoseTimeout = 0.3;  // s
  constexpr double kPoseTimeoutBehind = 0.1;  // s: 밀린 장은 짧게 — 자세가 없는 동안 (켠 직후) 기다림이 장 간격보다 길면 영영 못 따라잡는다
  // 표면은 지난번 걸린 시간의 2 배마다 (적어도 1 초): 표면이 차지하는 시간이 절반을 넘지 않는다 (쌓기는 한 장 3 ms 라 남은 절반이면 넉넉하고, 걸으며 보는 화면은 자주 바뀌어야 한다). 1 초마다로 묶었더니 한 번이 1 초인 큰 방에서는 쉬지 않고 표면만 뽑았다 (2026-12-23)
  double surfaced_at = -1e9, surface_period = 1.0;  // 마지막으로 표면을 낸 클라우드 시각 · 다음까지 (s)
  bool slow = false;                                // 지난 표면이 장 간격보다 오래 걸렸다
  bool unsurfaced = false;                          // 쌓기만 하고 아직 표면으로 안 낸 장이 있다
  double last_stamp = 0.0;                          // 그 마지막 장
  std::size_t no_pose = 0;
  std::unique_ptr<TsdfMap> map;
  CloudHistory history;  // 쌓은 장들 (enable_reintegration)
  struct Rebuild {       // loop 뒤 고친 자세로 다시 쌓는 중인 지도 — 다 되면 map 과 바꾼다 (그때까지 화면은 옛 지도)
    std::unique_ptr<TsdfMap> map;
    std::size_t next = 0;  // 앞에서부터 넣은 장 수
    bool lost = false;     // loop 때문이 아니라 장치가 죽어 map 을 잃었다: 다 될 때까지 map 의 표면을 내지 않는다
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  };
  std::unique_ptr<Rebuild> rebuild;
  std::string gone;  // 장치가 죽어 지도를 잃었고 되살릴 장도 없다: 그 까닭 (비우거나 다시 쌓을 때까지)
  const auto limit = [this] { return static_cast<std::size_t>(reintegration_memory_mb_.value() * 1e6); };
  const auto start_rebuild = [&] {
    rebuild = std::make_unique<Rebuild>();
    rebuild->map = std::make_unique<TsdfMap>(map->options());  // 앞서 cpu 로 바뀌었어도 고른 장치부터 다시: 메모리가 비었으면 돌아간다
    rebuild->map->carve_free_space(map->carves_free_space());
  };
  // 장치의 탈을 본다: 잃었으면 갖고 있던 장으로 다시 쌓기 시작하고, 달라진 것을 진단과 로그에
  const auto watch_device = [&] {
    if (map && map->lost()) {
      map->found();
      if (history.shots().empty()) gone = map->fault();
      else if (!rebuild) start_rebuild();
      if (rebuild) rebuild->lost = true;
    }
    std::string trouble = !gone.empty() ? "the GPU failed, the map until then is lost: " + gone : rebuild && rebuild->lost ? "the GPU failed, building the map again: " + map->fault() : map && !map->fault().empty() ? "now on the cpu: " + map->fault() : "";
    std::string before;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (map) stats_.device = map->backend_name();
      stats_.reintegrating = rebuild != nullptr;
      before = std::exchange(stats_.trouble, trouble);
    }
    if (!trouble.empty() && trouble != before) logger().warn("PointCloudReconstructionNode: %s", trouble.c_str());
  };
  // 옛 장을 count 개까지 넣는다. 다 넣었으면 바꾸고 표면을 낸다
  const auto advance = [&](std::size_t count) {
    const auto& shots = history.shots();
    for (; count > 0 && rebuild->next < shots.size(); --count, ++rebuild->next) {
      const auto& old = shots[rebuild->next];
      const auto pose = history.corrected(rebuild->next);
      for (const auto& [cloud_from_view, bytes] : old.views) rebuild->map->integrate(TsdfView::unpack(bytes), srf_engine::math::compose(pose, cloud_from_view), old.stamp);
      if (rebuild->map->lost()) {  // 이 장치도 죽었다. 이제 cpu 다: 처음부터
        rebuild->map->found(), rebuild->next = 0;
        return;
      }
    }
    if (rebuild->next < shots.size()) return;
    history.settle();
    map = std::move(rebuild->map);
    surface_cache_.clear(), mesh_revision_ = 0;
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - rebuild->start).count(), stamp = shots.back().stamp;
    const char* why = rebuild->lost ? "잃은 지도를" : "loop 뒤 고친 자세로";
    rebuild.reset(), gone.clear();
    history.thin(limit());
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++stats_.reintegrations, stats_.reintegration_s = took, stats_.reintegrating = false;
      if (mesh_job_ && mesh_job_->clear) mesh_published_ = false;  // 버리는 것이 첫 전체였다
      mesh_job_.reset(), stats_.mesh_busy = false;
      stats_.history_shots = shots.size(), stats_.history_bytes = history.bytes();
    }
    mesh_at_ = -1e9;
    const double surface_s = publish_surface(*map, stamp, 0.0);
    surfaced_at = stamp, surface_period = std::max(1.0, 2.0 * surface_s), unsurfaced = false;
    logger().info("PointCloudReconstructionNode: %s 다시 쌓았다 — %zu 장 · %.1f s · 보관 %.0f MB", why, shots.size(), took, static_cast<double>(history.bytes()) * 1e-6);
  };
  std::vector<std::array<float, 3>> points;
  std::vector<std::array<std::uint8_t, 3>> colors;
  std::optional<srf_engine::msgs::Transform> floor_fix;  // 마지막으로 찾은 바닥 보정과 그 시각
  double floor_fix_at = -1.0;
  while (true) {
    watch_device();
    srf_engine::msgs::PointCloud2 cloud;
    double pose_timeout = kPoseTimeout;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      const auto ready = [&] { return closing_ || reset_ || !pending_tsdf_.empty() || pending_clear_.has_value() || pending_path_.has_value() || rebuild != nullptr; };
      if (!unsurfaced) {
        while (!cv_.wait_for(lock, std::chrono::seconds(1), ready)) {  // 구름이 안 와도: 처음 붙은 화면 · 바뀐 fill_holes 에 지금 지도의 메시를 낸다
          lock.unlock();
          if (map && mesh_due()) mesh_at_ = -1e9, request_mesh(*map, last_stamp);
          lock.lock();
        }
      } else if (!cv_.wait_for(lock, std::chrono::seconds(1), ready)) {  // 구름이 끊겼다 (걷기를 끝냈다): 쌓기만 한 마지막 장까지 표면에 담는다
        lock.unlock();
        publish_surface(*map, last_stamp, 0.0);
        surfaced_at = last_stamp, unsurfaced = false;
        continue;
      }
      if (closing_) return;
      if (reset_) {  // 비우고 빈 표면 · 물체를 바로 낸다 (화면 · 형태 마커가 따라 지워진다). 다음 클라우드에 처음부터
        reset_ = false, unsurfaced = false;
        map.reset(), rebuild.reset(), history.clear(), gone.clear(), pending_path_.reset();
        surface_cache_.clear(), mesh_revision_ = 0;
        stats_.history_shots = stats_.history_bytes = 0, stats_.reintegrating = false;
        stats_.blocks = stats_.surface = stats_.objects = 0;
        const auto loaded = slam_mode_ == "idle" ? nullptr : loaded_surface_;  // 멈춘 동안은 불러온 지도도 숨긴다 (2D 지도처럼)
        lock.unlock();
        srf_engine::msgs::MapMarkers none;
        none.header = {0.0, map_frame_};
        objects_publisher_.publish(std::move(none));
        surface_publisher_.publish(loaded ? mark_loaded(make_cloud(loaded->positions, loaded->colors, map_frame_, 0.0), 0) : make_cloud({}, {}, map_frame_, 0.0));  // 불러온 지도는 남는다
        mesh_at_ = -1e9;
        {
          std::lock_guard<std::mutex> mesh_lock(mutex_);
          mesh_job_.reset(), mesh_clear_ = true;  // 화면의 면도 비운다 (만들던 것이 있으면 그것을 낸 뒤에)
        }
        cv_.notify_all();
        srf_engine::msgs::MapMarkers no_floor;
        no_floor.header = {0.0, map_frame_};
        floor_publisher_.publish(std::move(no_floor));
        logger().info("PointCloudReconstructionNode: 초기화 — 다시 만든 세계를 비웠다");
        continue;
      }
      if (pending_clear_) {  // 비우기만 할 장 (3D 라이다) 먼저: 카메라 장이 늘 밀려 있어 뒤로 두면 차례가 안 온다 (integrate_period 로 이미 솎았다)
        cloud = std::move(*pending_clear_);
        pending_clear_.reset();
        lock.unlock();
        if (map) clear_with(cloud, *map);
        continue;
      }
      if (pending_path_ && !rebuild) {  // SLAM 이 loop 를 닫아 지나온 자세를 고쳤다. 다시 쌓는 도중에 또 닫혔으면 하던 것을 끝내고 마지막 것으로 (처음부터 다시 하면 잇달아 닫힐 때 끝나지 않는다)
        const auto path = std::move(*pending_path_);
        pending_path_.reset();
        lock.unlock();
        if (map && history.correct(path) && history.moved()) start_rebuild();
        lock.lock();
        stats_.reintegrating = rebuild != nullptr;
        continue;
      }
      if (pending_tsdf_.empty()) {  // 새 장이 없는 틈에 (rebuild 일 때만 여기 온다)
        lock.unlock();
        advance(10);
        continue;
      }
      cloud = std::move(pending_tsdf_.front());
      pending_tsdf_.pop_front();
      pose_timeout = pending_tsdf_.empty() ? kPoseTimeout : kPoseTimeoutBehind;
    }
    if (!read_cloud(cloud, points, colors)) continue;
    std::vector<std::array<float, 3>> viewpoints;
    const bool viewed = srf_engine::read_viewpoints(cloud, viewpoints);
    srf_engine::msgs::Transform map_from_camera;
    CloudHistory::Shot shot;
    bool keep = enable_reintegration_.value();
    try {
      // 그 시각의 자세를 기다린다 (tf2 의 MessageFilter 처럼): 구름은 자세보다 먼저 온다 — ICP 는 이 구름으로 자세를 구하고, map → odom 은 50 ms 마다 나온다.
      //   안 기다리니 실물에서는 모든 장을 버려 3D 지도가 안 쌓였다 (2026-12-22)
      map_from_camera = tf_buffer_.lookup_transform(map_frame_, cloud.header.frame_id, cloud.header.stamp, pose_timeout).transform;
    } catch (const std::exception& error) {  // 그 시각의 위치를 모른다 (지도가 없거나 위치 추정 전)
      if (++no_pose % 25 == 1) logger().warn("PointCloudReconstructionNode: 자세를 몰라 버린 장 %zu — %s", no_pose, error.what());
      continue;
    }
    if (keep) try {  // 고친 자세로 옮길 때 쓸 것: 그 시각의 odom 자세 둘
        const auto odom_from_cloud = tf_buffer_.lookup_transform(odom_frame_.value(), cloud.header.frame_id, cloud.header.stamp).transform;
        shot.odom_from_base = tf_buffer_.lookup_transform(odom_frame_.value(), base_frame_.value(), cloud.header.stamp).transform;
        shot.map_from_odom = srf_engine::math::compose(map_from_camera, srf_engine::math::inverse(odom_from_cloud));
      } catch (const std::exception&) {  // odom 이 없다 (자세를 다른 데서 받는다): 고칠 수 없으니 갖고 있지 않는다
        keep = false;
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
    options.clear_range = clear_range_m_.value();
    options.occluded_clear = occluded_clear_m_.value();
    options.device = device_.value();
    options.depth_noise = depth_noise_.value();
    options.min_weight = min_weight_.value();
    options.min_view_angle = min_view_angle_deg_.value() * M_PI / 180.0;
    options.weight_by_range = weight_by_range_.value();
    if (!map || map->options().voxel_size != options.voxel_size || map->options().truncation != options.truncation ||
        map->options().max_weight != options.max_weight || map->options().decay_half_life != options.decay_half_life ||
        map->options().max_range != options.max_range || map->options().clear_range != options.clear_range || map->options().occluded_clear != options.occluded_clear || map->options().device != options.device ||
        map->options().depth_noise != options.depth_noise || map->options().min_weight != options.min_weight || map->options().min_view_angle != options.min_view_angle || map->options().weight_by_range != options.weight_by_range) {
      map = std::make_unique<TsdfMap>(options), gone.clear();  // 값이 바뀌면 처음부터
      surface_cache_.clear(), mesh_revision_ = 0;
      if (rebuild) rebuild->map = std::make_unique<TsdfMap>(options), rebuild->next = 0;
      logger().info("PointCloudReconstructionNode: TSDF %s · voxel %.3f m · truncation %.3f m", map->backend_name().c_str(), options.voxel_size,
                    options.truncation);
    }
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    // fill_holes 가 full 이고 받는 쪽이 있을 때만 "비었다" 도 쌓는다. 방금 켰으면 갖고 있던 장들로 지난 것까지 채운다
    if (const bool space = std::isinf(fill_holes_diameter(fill_holes_.value()).value_or(0.0)) && mesh_wanted(); space != map->carves_free_space()) {
      map->carve_free_space(space);
      for (std::size_t i = 0; space && i < history.shots().size(); ++i)
        for (const auto& [cloud_from_view, bytes] : history.shots()[i].views) map->carve(TsdfView::unpack(bytes), srf_engine::math::compose(history.shots()[i].map_from_cloud, cloud_from_view));
    }
    const auto t0 = Clock::now();
    const auto views = split_views(*map, points, colors, viewpoints, viewed);
    for (const auto& [cloud_from_view, view] : views) map->integrate(view, srf_engine::math::compose(map_from_camera, cloud_from_view), cloud.header.stamp);  // 같은 stamp: 감쇠는 첫 센서에서 한 번만
    const double integrate_ms = ms_since(t0);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.integrate_ms = integrate_ms;
    }
    if (keep) {
      shot.stamp = cloud.header.stamp, shot.map_from_cloud = map_from_camera;
      for (const auto& [cloud_from_view, view] : views) shot.views.emplace_back(cloud_from_view, view.pack());
      history.add(std::move(shot), rebuild ? std::numeric_limits<std::size_t>::max() : limit());  // 다시 쌓는 동안은 차례가 바뀌지 않게 솎지 않는다
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.history_shots = history.shots().size(), stats_.history_bytes = history.bytes();
    } else if (!enable_reintegration_.value()) {
      history.clear(), rebuild.reset();
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.history_shots = stats_.history_bytes = 0, stats_.reintegrating = false;
    }
    if (rebuild) advance(5);
    bool surface_now = true;
    {  // 쌓기는 몇 ms, 표면은 방이 커지면 1 초: 밀리거나 표면이 느리면 쌓기만 하고 넘어간다 (장마다 표면을 내니 808 장 중 485 장을 못 쌓았다, 2026-12-22)
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.floor_fit = floor_fit_.value();
      if (fit_found) stats_.floor_fit_dz = fit_dz, stats_.floor_fit_tilt_deg = fit_tilt;
      else if (stats_.floor_fit) ++stats_.floor_fit_misses;
      surface_now = !(slow || !pending_tsdf_.empty()) || std::abs(cloud.header.stamp - surfaced_at) >= surface_period;
      if (rebuild && rebuild->lost) surface_now = false;  // 방금 다시 시작한 map 은 거의 비었다
      if (!surface_now) ++stats_.clouds, unsurfaced = true, last_stamp = cloud.header.stamp;
    }
    if (!surface_now) continue;
    last_stamp = cloud.header.stamp;
    const double took = publish_surface(*map, cloud.header.stamp, integrate_ms);
    surfaced_at = cloud.header.stamp, surface_period = std::max(1.0, 2.0 * took), slow = took > integrate_period_.value(), unsurfaced = false;
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.clouds;
  }
}

}  // namespace srf_point_cloud_reconstruction
