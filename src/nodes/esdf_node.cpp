#include "srf_point_cloud_reconstruction/nodes/esdf_node.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include "srf_engine/qos.hpp"
#include "srf_point_cloud_reconstruction/cloud_io.hpp"

namespace srf_point_cloud_reconstruction {
namespace {
srf_engine::msgs::rcl_interfaces::ParameterDescriptor read_only() {
  srf_engine::msgs::rcl_interfaces::ParameterDescriptor d;
  d.read_only = true;
  return d;
}
const auto positive = [](const double& v) { return v > 0.0; };
}  // namespace

EsdfNode::EsdfNode(srf_engine::Context& context, std::string name, std::map<std::string, srf_engine::ParamValue> parameters)
    : Node(context, std::move(name), std::move(parameters)),
      global_frame_(declare_parameter<std::string>("global_frame", "odom", read_only())),
      integrate_period_(declare_parameter<double>("integrate_period", 0.2, positive)),
      min_weight_(declare_parameter<double>("min_weight", 2.0, positive)),  // 물체로 믿을 가중치 하한 (tests/arm-planning 에서 잰 값)
      unobserved_value_(declare_parameter<double>("esdf_and_gradients_unobserved_value", -1000.0)),
      smallest_piece_(declare_parameter<std::int64_t>("smallest_piece", 0, [](const std::int64_t& v) { return v >= 0; })),  // 0 = 조각도 다 물체로 본다
      distance_(declare_parameter<std::string>("device", "auto", read_only()).value()) {
  options_.device = get_parameter_as<std::string>("device");
  options_.voxel_size = declare_parameter<double>("voxel_size", 0.01, read_only(), [](const double& v) { return v >= 0.002 && v <= 0.1; }).value();
  options_.max_range = declare_parameter<double>("max_range_m", 3.0, read_only(), positive).value();
  options_.clear_range = declare_parameter<double>("clear_range_m", 8.0, read_only(), positive).value();
  const auto cloud_topic = declare_parameter<std::string>("cloud_topic", srf_engine::POINTS_TOPIC_NAME, read_only()).value();
  reset();
  tf_listener_ = std::make_unique<srf_tf::TransformListener>(tf_buffer_, *this);
  subscribe<srf_engine::msgs::PointCloud2>(cloud_topic, [this](const srf_engine::msgs::PointCloud2& cloud) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_ = cloud;
    }
    cv_.notify_one();
  }, srf_engine::QOS_SENSOR_DATA);
  namespace nvblox = srf_engine::msgs::nvblox_msgs;
  create_service<nvblox::EsdfAndGradientsRequest, nvblox::EsdfAndGradientsResponse>(Node::name() + "/get_esdf_and_gradient", [this](const nvblox::EsdfAndGradientsRequest& request) { return esdf(request); });
  worker_ = std::thread([this] { loop(); });
  logger().info("Esdf: %s → %s/get_esdf_and_gradient (%s, 칸 %.3f m, 지도 %s · 거리 %s)", cloud_topic.c_str(), Node::name().c_str(), global_frame_.value().c_str(), options_.voxel_size, map_->backend_name().c_str(), distance_.backend_name().c_str());
}

EsdfNode::~EsdfNode() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
  }
  cv_.notify_one();
  worker_.join();
  shutdown();  // 구독 · 서비스가 멤버를 만지기 전에 멈춘다
}

void EsdfNode::reset() {
  map_ = std::make_unique<TsdfMap>(options_);
  map_->carve_free_space(true);
}

void EsdfNode::loop() {
  std::vector<std::array<float, 3>> points;
  std::vector<std::array<std::uint8_t, 3>> colors;
  double last = -1e18;
  std::optional<srf_engine::msgs::Vector3> camera;
  std::size_t no_pose = 0;
  while (true) {
    srf_engine::msgs::PointCloud2 cloud;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] { return closing_ || pending_.has_value(); });
      if (closing_) return;
      cloud = std::move(*pending_);
      pending_.reset();
    }
    const double stamp = cloud.header.stamp;
    if (stamp >= last && stamp - last < integrate_period_.value()) continue;
    srf_engine::msgs::Transform pose;
    try {
      pose = tf_buffer_.lookup_transform(global_frame_.value(), cloud.header.frame_id, stamp, 0.2).transform;  // 구름이 TF 보다 먼저 온다
    } catch (const std::exception& error) {
      if (++no_pose % 25 == 1) logger().warn("Esdf: 자세를 몰라 버린 장 %zu — %s", no_pose, error.what());
      continue;
    }
    if (!read_cloud(cloud, points, colors)) continue;
    const auto& t = pose.translation;
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (camera && stamp - last < 1.0 && std::hypot(t.x - camera->x, t.y - camera->y, t.z - camera->z) > 1.0) {
      logger().warn("Esdf: %s 자세가 1 m 넘게 뛰었다 — 지도를 비운다", global_frame_.value().c_str());
      reset();
    }
    camera = t, last = stamp;
    const bool fine = map_->fault().empty();
    map_->integrate(points, {}, pose, stamp);
    if (fine && !map_->fault().empty()) logger().warn("Esdf: 지도를 cpu 로 바꿨다%s — %s", map_->lost() ? " (그때까지의 것은 잃었다)" : "", map_->fault().c_str());
    stamp_ = stamp;
  }
}

srf_engine::msgs::nvblox_msgs::EsdfAndGradientsResponse EsdfNode::esdf(const srf_engine::msgs::nvblox_msgs::EsdfAndGradientsRequest& request) {
  srf_engine::msgs::nvblox_msgs::EsdfAndGradientsResponse out;
  if (!request.use_aabb || request.frame_id != global_frame_.value()) {
    logger().warn("Esdf: %s 의 상자 (use_aabb) 로만 묻는다 (온 것: '%s')", global_frame_.value().c_str(), request.frame_id.c_str());
    return out;
  }
  const double voxel = options_.voxel_size;
  const std::array<double, 3> low{request.aabb_min_m.x, request.aabb_min_m.y, request.aabb_min_m.z}, size{request.aabb_size_m.x, request.aabb_size_m.y, request.aabb_size_m.z};
  EsdfBox box;
  for (std::size_t k = 0; k < 3; ++k) {
    if (!std::isfinite(low[k]) || std::abs(low[k]) > 1000.0 || !(size[k] > 0.0) || size[k] / voxel > 400.0) return logger().warn("Esdf: 상자가 이상하거나 너무 크다 (축마다 400 칸까지)"), out;
    box.low[k] = static_cast<int>(std::floor(low[k] / voxel + 1e-6));
    box.size[k] = static_cast<int>(std::ceil((low[k] + size[k]) / voxel - 1e-6)) - box.low[k];
  }
  std::lock_guard<std::mutex> lock(map_mutex_);
  if (stamp_ == 0.0) return out;  // 아직 아무것도 안 쌓았다
  auto cells = label_cells(*map_, box, static_cast<float>(min_weight_.value()));
  drop_floating(cells, box.size, static_cast<std::size_t>(smallest_piece_.value()));
  const auto far = distance_.distance_to(cells, EsdfCell::kOccupied, box.size, voxel);
  out.header = {stamp_, global_frame_.value()};
  out.origin_m = {box.low[0] * voxel, box.low[1] * voxel, box.low[2] * voxel};
  out.voxel_size_m = static_cast<float>(voxel);
  const auto nx = static_cast<std::uint32_t>(box.size[0]), ny = static_cast<std::uint32_t>(box.size[1]), nz = static_cast<std::uint32_t>(box.size[2]);
  auto& array = out.esdf_and_gradients;
  array.dim = {{"x", nx, nx * ny * nz}, {"y", ny, ny * nz}, {"z", nz, nz}};
  array.data.resize(cells.size());
  const float half = static_cast<float>(voxel / 2);
  std::size_t at = 0;
  for (std::size_t x = 0; x < nx; ++x)
    for (std::size_t y = 0; y < ny; ++y)
      for (std::size_t z = 0; z < nz; ++z, ++at) {
        const std::size_t i = x + nx * (y + std::size_t{ny} * z);
        // shortcut: 물체 속의 깊이는 재지 않는다 (늘 −반 칸), 밀어내는 최적화를 붙이면 속의 거리도
        array.data[at] = cells[i] == EsdfCell::kUnobserved ? static_cast<float>(unobserved_value_.value()) : cells[i] == EsdfCell::kOccupied ? -half : std::min(far[i] - half, 1e6F);
      }
  out.success = true;
  return out;
}

}  // namespace srf_point_cloud_reconstruction
