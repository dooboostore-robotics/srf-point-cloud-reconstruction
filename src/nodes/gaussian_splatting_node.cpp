#include "srf_point_cloud_reconstruction/nodes/gaussian_splatting_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <utility>

#include "fill_holes_parameter.hpp"
#include "srf_engine/cloud_io.hpp"
#include "srf_engine/keyframe_cloud_io.hpp"
#include "srf_engine/math.hpp"
#include "srf_engine/qos.hpp"
#include "srf_engine/util/strings.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace srf_point_cloud_reconstruction {
namespace {
namespace math = srf_engine::math;
namespace msgs = srf_engine::msgs;
using Clock = std::chrono::steady_clock;

constexpr double kPoseTimeout = 0.3;   // s: 사진이 TF 보다 먼저 온다
constexpr double kPoseLate = 0.5;      // s: 자세가 이보다 늦으면 끊긴 것이다
constexpr double kPairWithin = 0.020;  // s: 깊이와 색이 이보다 멀면 짝이 아니다
constexpr double kBlurRange = 2.0;     // m: 흔들림은 이 거리의 물체로 셈한다
constexpr std::size_t kColors = 10;    // 깊이를 기다리는 색 사진
constexpr std::int64_t kMostPhotos = 1000;  // 848 x 480 이면 장치에 2.5 GB

const msgs::rcl_interfaces::ParameterDescriptor kReadOnly = [] {
  msgs::rcl_interfaces::ParameterDescriptor d;
  d.read_only = true;
  return d;
}();
const auto positive = [](const double& v) { return v > 0.0; };
const auto at_least_zero = [](const double& v) { return v >= 0.0; };

// ROS image_transport: camera_info 는 사진 토픽 옆에 있다
std::string info_topic(const std::string& image_topic) {
  const auto slash = image_topic.rfind('/');
  return (slash == std::string::npos ? std::string() : image_topic.substr(0, slash + 1)) + "camera_info";
}

double distance(const msgs::Transform& a, const msgs::Transform& b) { return std::hypot(a.translation.x - b.translation.x, a.translation.y - b.translation.y, a.translation.z - b.translation.z); }
double angle(const msgs::Transform& a, const msgs::Transform& b) {
  const auto q = math::compose(math::inverse(a), b).rotation;
  return 2.0 * std::atan2(std::hypot(q.x, q.y, q.z), std::abs(q.w));
}

// 저장한 지도의 면 (폴더의 surface.ply) 에서 구멍을 diameter (m, 무한 = full) 까지 채운 것. 덜 채웠으면 까닭을 note 에, 면이 없으면 std::runtime_error (까닭)
TsdfMesh filled_mesh(const std::filesystem::path& folder, double diameter, std::string& note) {
  TsdfMesh mesh;
  srf_engine::PlyMesh faces;
  const bool read = srf_engine::read_ply((folder / "surface.ply").string(), mesh.positions, mesh.colors, &faces) && !faces.triangles.empty();
  const auto clouds = folder / srf_engine::KEYFRAME_CLOUDS_FILE_NAME;
  const bool whole = read && faces.fill == "full";
  if (std::isinf(diameter) && !whole && std::filesystem::exists(clouds)) {  // 지도의 면은 덜 채워졌다: 지도의 3D 재료로 다시 쌓는다
    TsdfOptions options;  // 지도를 저장할 때의 값 (srf-cartographer map_mesh.cpp)
    options.voxel_size = 0.02, options.truncation = 0.06, options.max_range = 4.0, options.clear_range = 10.0, options.device = "cpu";
    TsdfMap map(options);
    map.carve_free_space(true);
    srf_engine::read_keyframe_clouds(clouds.string(), [&](srf_engine::KeyframeCloud&& cloud, std::size_t) {
      if (cloud.angle_step > 0.0F) map.integrate(cloud.points, cloud.colors, cloud.map_from_sensor, cloud.stamp);
      return true;
    });
    return map.closed_mesh();
  }
  if (!read) throw std::runtime_error("surface.ply 에 면이 없다");
  if (std::isinf(diameter) && !whole) note = " (surface.ply 의 면이 full 이 아니고 keyframe_clouds.bin 도 없다: 있는 면만 썼다)";
  mesh.triangles = std::move(faces.triangles), mesh.filled = faces.filled;
  if (std::isinf(diameter)) return mesh;
  mesh.triangles.resize(mesh.triangles.size() - mesh.filled), mesh.filled = 0;
  mesh.normals.assign(mesh.positions.size(), {0.0F, 0.0F, 0.0F});  // fill_holes 가 구멍과 바깥 둘레를 가르는 데 쓴다
  for (const auto& t : mesh.triangles) {
    const auto &p = mesh.positions[t[0]], &q = mesh.positions[t[1]], &r = mesh.positions[t[2]];
    for (std::size_t k = 0; k < 3; ++k) {
      const std::size_t a = (k + 1) % 3, b = (k + 2) % 3;
      const float n = (q[a] - p[a]) * (r[b] - p[b]) - (q[b] - p[b]) * (r[a] - p[a]);
      for (const auto v : t) mesh.normals[v][k] += n;
    }
  }
  fill_holes(mesh, diameter);
  return mesh;
}
}  // namespace

GaussianSplattingNode::GaussianSplattingNode(srf_engine::Context& context, std::string name, std::map<std::string, srf_engine::ParamValue> parameters)
    : Node(context, std::move(name), std::move(parameters)),
      enable_training_(declare_parameter<bool>("enable_training", true)),
      photo_period_(declare_parameter<double>("photo_period", 0.2, at_least_zero)),
      photo_distance_(declare_parameter<double>("photo_distance", 0.05, at_least_zero)),
      photo_angle_deg_(declare_parameter<double>("photo_angle_deg", 3.0, at_least_zero)),
      max_blur_px_(declare_parameter<double>("max_blur_px", 5.0, positive)),
      exposure_(declare_parameter<double>("exposure", 0.03, at_least_zero)),
      gpu_share_(declare_parameter<double>("gpu_share", 0.3, [](const double& v) { return v > 0.0 && v <= 1.0; })),
      idle_after_(declare_parameter<double>("idle_after", 2.0, at_least_zero)),
      image_period_(declare_parameter<double>("image_period", 1.0, positive)),
      max_photos_(declare_parameter<std::int64_t>("max_photos", 300, [](const std::int64_t& v) { return v >= 1 && v <= kMostPhotos; })),
      steps_(declare_parameter<std::int64_t>("steps", 20000, kReadOnly, [](const std::int64_t& v) { return v >= 1 && v <= 1000000; })),
      max_splats_(declare_parameter<std::int64_t>("max_splats", 500000, kReadOnly, [](const std::int64_t& v) { return v >= 1000 && v <= 5000000; })),
      sh_degree_(declare_parameter<std::int64_t>("sh_degree", 1, kReadOnly, [](const std::int64_t& v) { return v >= 0 && v <= 3; })),
      map_frame_(declare_parameter<std::string>("map_frame", "map", kReadOnly).value()),
      odom_frame_(declare_parameter<std::string>("odom_frame", "odom", kReadOnly).value()),
      base_frame_(declare_parameter<std::string>("base_frame", "base_footprint", kReadOnly).value()),
      device_(declare_parameter<std::string>("device", "auto", kReadOnly).value()) {
  fill_holes_ = declare_fill_holes([this](auto check) { return declare_parameter<std::string>("fill_holes", "full", check); });
  declare_parameter<std::string>("fill_holes_initial", fill_holes_.value(), kReadOnly);  // 켤 때의 값 (설정 파일): 화면이 본래 값을 보인다
  const auto color_topic = declare_parameter<std::string>("color_topic", "camera/color/image_raw", kReadOnly).value();
  const auto depth_topic = declare_parameter<std::string>("depth_topic", "camera/depth/image_rect_raw", kReadOnly).value();
  const auto map_path_topic = declare_parameter<std::string>("map_path_topic", srf_engine::MAP_PATH_TOPIC_NAME, kReadOnly).value();
  const auto slam_status_topic = declare_parameter<std::string>("slam_status_topic", "", kReadOnly).value();
  const auto image_topic = declare_parameter<std::string>("image_topic", "gaussian_splatting/image", kReadOnly).value();
  switch_topic(image_topic, {.parameter = "enable_image"});
  image_publisher_ = create_publisher<msgs::Image>(image_topic, srf_engine::QOS_SENSOR_DATA);
  tf_listener_ = std::make_unique<srf_tf::TransformListener>(tf_buffer_, *this);
  subscribe<msgs::Image>(color_topic, [this](const msgs::Image& m) {
    if (!enable_training_.value()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    colors_.push_back(m);
    if (colors_.size() > kColors) colors_.pop_front();
  }, srf_engine::QOS_SENSOR_DATA);
  subscribe<msgs::Image>(depth_topic, [this](const msgs::Image& m) {
    if (!enable_training_.value()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (slam_mode_ == "idle") return;
      depth_ = m;  // 배우느라 늦으면 이것으로 바뀐다
    }
    cv_.notify_all();
  }, srf_engine::QOS_SENSOR_DATA);
  for (const auto& [topic, camera] : {std::pair{color_topic, &color_camera_}, std::pair{depth_topic, &depth_camera_}})
    subscribe<msgs::CameraInfo>(info_topic(topic), [this, camera](const msgs::CameraInfo& m) {
      std::lock_guard<std::mutex> lock(mutex_);
      *camera = m;
    }, srf_engine::QOS_SENSOR_DATA);
  if (!map_path_topic.empty())
    subscribe<msgs::Path>(map_path_topic, [this](const msgs::Path& m) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        path_ = m;  // 늘 전부 담겨 온다
      }
      cv_.notify_all();
    }, srf_engine::QOS_LATCHED);
  if (!slam_status_topic.empty())
    subscribe<msgs::String>(slam_status_topic, [this](const msgs::String& m) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (m.data == slam_mode_) return;
        slam_mode_ = m.data, reset_ = true;  // 새 탐사 · 바닥에 맞춰 세움 · 위치 추정: 앞의 사진은 다른 좌표계의 것이다
      }
      cv_.notify_all();
    }, srf_engine::QOS_LATCHED);
  create_service<msgs::String, msgs::Bool>(Node::name() + "/save", [this, closing = closing_services_](const msgs::String& request) {
    const std::shared_lock<std::shared_mutex> open(closing->mutex);
    if (closing->closed) return msgs::Bool{false};
    const std::filesystem::path path(request.data);
    std::string filled = "0";  // 채운 것은 파일에만 얹는다: 배우는 스플랫은 그대로라 fill_holes 를 바꿔 다시 저장하면 된다
    std::string note;
    std::optional<TsdfMesh> mesh;
    if (const double diameter = *fill_holes_diameter(fill_holes_.value()); diameter > 0.0 && stats().splats > 0 && path.extension() == ".ply") {
      try {
        mesh = filled_mesh(path.parent_path(), diameter, note);
      } catch (const std::exception& error) {
        filled = std::string("못 채웠다: ") + error.what();
        logger().warn("GaussianSplattingNode: fill_holes %s — %s", fill_holes_.value().c_str(), filled.c_str());
      }
    }
    follow();  // 아직 안 옮긴 loop 가 있으면 먼저: 지도와 같은 자리로 적는다
    Splats splats;
    {
      std::lock_guard<std::mutex> lock(trainer_mutex_);
      if (trainer_) splats = mesh ? trainer_->filled(*mesh) : trainer_->splats();
      if (trainer_ && mesh) filled = std::to_string(splats.size() - trainer_->size()) + note;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      filled_ = filled;
    }
    const bool saved = path.extension() == ".ply" && splats.size() > 0 && write_splats(path.string(), splats);
    if (saved) logger().info("GaussianSplattingNode: 스플랫 %zu 개를 %s 에 저장했다 — 그 가운데 구멍을 채운 것 %s", splats.size(), path.c_str(), filled.c_str());
    else logger().warn("GaussianSplattingNode: %s 에 저장하지 못했다 (스플랫 %zu 개, 이름은 .ply)", path.c_str(), splats.size());
    return msgs::Bool{saved};
  });
  create_service<msgs::TriggerRequest, msgs::TriggerResponse>(Node::name() + "/reset", [this, closing = closing_services_](const msgs::TriggerRequest&) {
    const std::shared_lock<std::shared_mutex> open(closing->mutex);
    if (closing->closed) return msgs::TriggerResponse{false, "노드가 끝났다"};
    {
      std::lock_guard<std::mutex> lock(mutex_);
      reset_ = true;
    }
    cv_.notify_all();
    return msgs::TriggerResponse{true, "스플랫을 비웠다"};
  });
  create_timer(1.0, [this] { publish_status(); });
  worker_ = std::thread([this] { loop(); });
  logger().info("GaussianSplattingNode: %s · %s → %s · %s/save", color_topic.c_str(), depth_topic.c_str(), image_topic.c_str(), Node::name().c_str());
}

GaussianSplattingNode::~GaussianSplattingNode() {
  {
    std::lock_guard<std::shared_mutex> lock(closing_services_->mutex);  // 도는 저장을 기다린다
    closing_services_->closed = true;
  }
  shutdown();  // 콜백이 아래에서 지우는 멤버를 더 만지지 못하게
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
  }
  cv_.notify_all();
  worker_.join();
}

GaussianSplattingNode::Stats GaussianSplattingNode::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

void GaussianSplattingNode::loop() {
  auto rest_until = Clock::now(), photo_seen = Clock::now() - std::chrono::hours(1), drawn = photo_seen;
  while (true) {
    std::optional<msgs::Image> depth;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      const auto ready = [this] { return closing_ || reset_ || (stats_.error.empty() && (depth_.has_value() || path_.has_value())); };
      const bool learning = trainer_ && stats_.error.empty() && enable_training_.value() && stats_.photos > 0 && stats_.splats > 0 && stats_.steps < stats_.steps_total;
      if (learning) cv_.wait_until(lock, rest_until, ready);
      else cv_.wait_for(lock, std::chrono::seconds(1), ready);
      if (closing_) return;
      if (reset_) {
        reset_ = false;
        colors_.clear(), depth_.reset(), path_.reset();
        stats_ = {};
        lock.unlock();
        std::lock_guard<std::mutex> trainer_lock(trainer_mutex_);
        trainer_.reset(), poses_.clear(), photos_.clear(), last_photo_.reset(), last_photo_at_ = -1e18;
        continue;
      }
      if (!stats_.error.empty()) continue;  // 멈췄다: reset 까지
      depth.swap(depth_);
    }
    try {
      follow();
      if (depth && take(*depth)) photo_seen = Clock::now();
      if (!enable_training_.value()) continue;
      const Stats before = stats();
      if (before.photos == 0 || before.splats == 0 || before.steps >= before.steps_total || Clock::now() < rest_until) continue;
      const auto start = Clock::now();
      double loss = 0.0;
      {
        std::lock_guard<std::mutex> lock(trainer_mutex_);
        loss = trainer_->step();
        std::lock_guard<std::mutex> stats_lock(mutex_);
        stats_.steps = trainer_->steps_done(), stats_.splats = trainer_->size();
      }
      if (Clock::now() - drawn > std::chrono::duration<double>(image_period_.value())) drawn = Clock::now(), draw();
      const std::chrono::duration<double> took = Clock::now() - start;
      const bool walking = Clock::now() - photo_seen < std::chrono::duration<double>(idle_after_.value());
      const auto rest = walking ? took * (1.0 / gpu_share_.value() - 1.0) : std::chrono::duration<double>(0);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.loss = stats_.steps <= 1 ? loss : 0.98 * stats_.loss + 0.02 * loss, stats_.step_ms = took.count() * 1e3;
        const double left = static_cast<double>(stats_.steps_total - stats_.steps) * (took + rest).count();
        stats_.remaining = stats_.steps >= stats_.steps_total ? 0.0 : stats_.remaining <= 0.0 ? left : 0.95 * stats_.remaining + 0.05 * left;
      }
      rest_until = Clock::now() + std::chrono::duration_cast<Clock::duration>(rest);
    } catch (const std::exception& error) {
      std::string lost;
      {  // GPU 메모리를 SLAM 과 3D 지도에 돌려준다. 배운 것은 PC 에 남아 저장된다
        std::lock_guard<std::mutex> lock(trainer_mutex_);
        try {
          if (trainer_) trainer_->leave_gpu();
        } catch (const std::exception&) {
          trainer_.reset(), lost = " · 배운 스플랫도 잃었다";
        }
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.error = error.what() + lost;
        if (trainer_) stats_.splats = trainer_->size(), stats_.device = trainer_->backend_name();
        else stats_.splats = 0;
      }
      logger().error("GaussianSplattingNode: 멈췄다 — %s (%s/reset 으로 다시 시작)", error.what(), name().c_str());
    }
  }
}

// 새 map_path 가 있으면 고친 자세로 사진과 스플랫을 옮긴다 (배우는 스레드 · 저장 서비스)
void GaussianSplattingNode::follow() {
  std::lock_guard<std::mutex> lock(trainer_mutex_);
  std::optional<msgs::Path> path;
  {
    std::lock_guard<std::mutex> path_lock(mutex_);
    path.swap(path_);
  }
  if (!path || !trainer_ || !poses_.correct(*path) || !poses_.moved()) return;
  std::vector<msgs::Transform> poses;
  for (const std::size_t i : photos_) poses.push_back(poses_.corrected(i));
  trainer_->move(poses);
  poses_.settle();
  logger().info("GaussianSplattingNode: loop 뒤 고친 자세로 사진 %zu 장을 옮겼다", photos_.size());
}

// 못 쓰는 사진: 그 장만 버린다. 까닭은 바뀔 때만 적는다
void GaussianSplattingNode::reject(const std::string& reason) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++stats_.bad;
  if (std::exchange(stats_.complaint, reason) != reason) logger().warn("GaussianSplattingNode: 사진을 버렸다 — %s", reason.c_str());
}

// 깊이 한 장과 가장 가까운 색 사진 → 흔들리지 않고 새 자리면 배울 사진으로
bool GaussianSplattingNode::take(const msgs::Image& depth) {
  msgs::Image color;
  msgs::CameraInfo color_camera, depth_camera;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto nearest = std::min_element(colors_.begin(), colors_.end(), [&](const auto& a, const auto& b) { return std::abs(a.header.stamp - depth.header.stamp) < std::abs(b.header.stamp - depth.header.stamp); });
    if (nearest == colors_.end() || std::abs(nearest->header.stamp - depth.header.stamp) > kPairWithin || !color_camera_ || !depth_camera_) return true;
    color = *nearest, color_camera = *color_camera_, depth_camera = *depth_camera_;
  }
  if ((color.encoding != "rgb8" && color.encoding != "bgr8") || depth.encoding != "16UC1") {
    reject("색은 rgb8 · bgr8, 깊이는 16UC1 이어야 한다 (온 것: " + color.encoding + " · " + depth.encoding + ")");
    return true;
  }
  const double stamp = color.header.stamp;
  // 걷기가 끝나 자세가 끊긴 뒤에도 카메라는 돈다: 장마다 kPoseTimeout 을 기다리면 배우기가 밀린다
  try {
    if (tf_buffer_.lookup_transform(odom_frame_, color.header.frame_id).header.stamp < stamp - kPoseLate) return false;
  } catch (const std::exception&) {
    return false;
  }
  if (stamp >= last_photo_at_ && stamp - last_photo_at_ < photo_period_.value()) return true;
  CloudHistory::Shot shot;
  msgs::Transform odom_from_color, color_from_depth;
  double blur = 0.0;
  try {
    odom_from_color = tf_buffer_.lookup_transform(odom_frame_, color.header.frame_id, stamp, kPoseTimeout).transform;
    shot.map_from_odom = tf_buffer_.lookup_transform(map_frame_, odom_frame_, stamp, kPoseTimeout).transform;
    shot.odom_from_base = tf_buffer_.lookup_transform(odom_frame_, base_frame_, stamp, kPoseTimeout).transform;
    color_from_depth = tf_buffer_.lookup_transform(color.header.frame_id, stamp, depth.header.frame_id, depth.header.stamp, odom_frame_, kPoseTimeout).transform;
    // 노출하는 동안 화면이 흐른 px: 앞 50 ms 의 빠르기로 (뒤는 아직 안 왔다)
    const auto move = math::compose(math::inverse(odom_from_color), tf_buffer_.lookup_transform(odom_frame_, color.header.frame_id, stamp - 0.05, 0.0).transform);
    const auto p = math::apply(move, msgs::Vector3{0.0, 0.0, kBlurRange});
    blur = color_camera.k[0] * std::hypot(p.x, p.y) / std::max(p.z, 0.1) * exposure_.value() / 0.05;
  } catch (const std::exception&) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.no_pose;
    return false;
  }
  if (last_photo_ && distance(*last_photo_, odom_from_color) < photo_distance_.value() && angle(*last_photo_, odom_from_color) < photo_angle_deg_.value() * math::kPi / 180.0) return true;
  if (blur > max_blur_px_.value()) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.blurred;
    return true;
  }
  if (stats().steps >= steps_.value()) {  // 놓기만 하고 못 배운 스플랫은 흐린 점으로 남는다
    last_photo_ = odom_from_color, last_photo_at_ = stamp;
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.unlearned;
    return true;
  }
  SplatPhoto photo;
  photo.camera = color_camera;
  photo.map_from_camera = shot.map_from_cloud = math::compose(shot.map_from_odom, odom_from_color);
  if (color.encoding == "bgr8")
    for (std::size_t y = 0; y < color.height; ++y)
      for (std::size_t x = 0, at = y * (color.step > 0 ? color.step : color.width * 3); x < color.width && at + 2 < color.data.size(); ++x, at += 3) std::swap(color.data[at], color.data[at + 2]);
  if (color.encoding == "bgr8") color.encoding = "rgb8";
  photo.image = std::move(color);
  shot.stamp = stamp;
  std::lock_guard<std::mutex> lock(trainer_mutex_);
  if (!trainer_) trainer_ = std::make_unique<SplatTrainer>(Splats{}, SplatOptions{.steps = static_cast<int>(steps_.value()), .sh_degree = static_cast<int>(sh_degree_.value()), .max_splats = static_cast<std::size_t>(max_splats_.value()), .device = device_});
  try {
    photo.depth = align_depth(depth, depth_camera, color_camera, color_from_depth);
    trainer_->add(photo);
  } catch (const std::invalid_argument& error) {
    reject(error.what());
    return true;
  }
  photos_.push_back(poses_.shots().size());
  poses_.add(std::move(shot), static_cast<std::size_t>(-1));  // 자세만이라 줄이지 않는다 (한 장에 0.3 KB)
  std::size_t thinned = 0;
  for (; photos_.size() > 1 && static_cast<std::int64_t>(photos_.size()) > max_photos_.value(); ++thinned) photos_.erase(photos_.begin() + static_cast<std::ptrdiff_t>(trainer_->thin()));
  last_photo_ = odom_from_color, last_photo_at_ = stamp, photo_camera_ = color_camera;
  std::lock_guard<std::mutex> stats_lock(mutex_);
  if (stats_.thinned == 0 && thinned > 0) logger().info("GaussianSplattingNode: 사진 %lld 장이 찼다 (max_photos) — 새 사진마다 가장 겹친 사진을 하나 빼고 계속 배운다", static_cast<long long>(max_photos_.value()));
  stats_.thinned += thinned, stats_.photos = photos_.size(), stats_.steps_total = trainer_->steps_total(), stats_.splats = trainer_->size(), stats_.device = trainer_->backend_name();
  return true;
}

void GaussianSplattingNode::draw() {
  if (image_publisher_.get_subscription_count() == 0) return;
  msgs::Image image;
  {
    std::lock_guard<std::mutex> lock(trainer_mutex_);
    const auto& shot = poses_.shots().back();
    auto picture = trainer_->picture(photo_camera_, shot.map_from_cloud);
    image.header = photo_camera_.header, image.header.stamp = shot.stamp;
    image.width = photo_camera_.width, image.height = photo_camera_.height, image.encoding = "rgb8", image.step = image.width * 3;
    image.data = std::move(picture.rgb);
  }
  image_publisher_.publish(std::move(image));
}

void GaussianSplattingNode::publish_status() {
  if (!publishes(srf_engine::DIAGNOSTICS_TOPIC_NAME)) return;
  const Stats now_stats = stats();
  std::string filled;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    filled = filled_;
  }
  msgs::DiagnosticStatus status;
  status.name = name() + ": splats", status.hardware_id = context().name();
  const bool all_bad = now_stats.photos == 0 && now_stats.bad > 0;
  status.level = !now_stats.error.empty() ? 2 : enable_training_.value() && (all_bad || now_stats.unlearned > 0) ? 1 : 0;
  const auto photos = [](std::size_t n) { return std::to_string(n) + (n == 1 ? " photo" : " photos"); };
  status.message = !now_stats.error.empty() ? "stopped: " + now_stats.error : !enable_training_.value() ? "off" : all_bad ? "no photo fits: " + now_stats.complaint : now_stats.photos == 0 ? "waiting for photos"
                   : now_stats.unlearned > 0 ? "done, " + photos(now_stats.unlearned) + " after that not learned (steps)"
                   : now_stats.steps >= steps_.value() ? "done" : now_stats.steps >= now_stats.steps_total ? "done (for " + photos(now_stats.photos) + ")"
                                      : "building: " + std::to_string(100 * now_stats.steps / now_stats.steps_total) + " % · ~" + (now_stats.remaining < 90.0 ? std::to_string(std::lround(now_stats.remaining)) + " s" : std::to_string(std::lround(now_stats.remaining / 60.0)) + " min");
  status.values = {{"device", now_stats.device}, {"photos", std::to_string(now_stats.photos)}, {"photos_blurred", std::to_string(now_stats.blurred)}, {"photos_no_pose", std::to_string(now_stats.no_pose)}, {"photos_bad", std::to_string(now_stats.bad)}, {"photos_thinned", std::to_string(now_stats.thinned)}, {"photos_unlearned", std::to_string(now_stats.unlearned)}, {"splats", std::to_string(now_stats.splats)},
                   {"steps", std::to_string(now_stats.steps)}, {"steps_total", std::to_string(now_stats.steps_total)}, {"remaining_s", std::to_string(std::lround(now_stats.remaining))}, {"saved_filled", filled}, {"loss", srf_engine::strings::fixed(now_stats.loss, 4)}, {"step_ms", srf_engine::strings::fixed(now_stats.step_ms, 1)}};
  msgs::DiagnosticArray array;
  array.header.stamp = now();
  array.status.push_back(std::move(status));
  publish(srf_engine::DIAGNOSTICS_TOPIC_NAME, std::move(array));
}

}  // namespace srf_point_cloud_reconstruction
