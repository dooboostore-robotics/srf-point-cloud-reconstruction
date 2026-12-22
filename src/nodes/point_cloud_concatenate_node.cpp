#include "srf_point_cloud_reconstruction/nodes/point_cloud_concatenate_node.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "srf_engine/cloud_io.hpp"
#include "srf_engine/math.hpp"
#include "srf_engine/qos.hpp"
#include "srf_engine/util/strings.hpp"

namespace srf_point_cloud_reconstruction {

namespace {
bool has_rgb(const srf_engine::msgs::PointCloud2& cloud) {
  return std::any_of(cloud.fields.begin(), cloud.fields.end(),
                     [](const auto& f) { return f.name == "rgb" && f.datatype == srf_engine::msgs::PointField::FLOAT32; });
}

// x · y · z [+ rgb] [+ vp_x · vp_y · vp_z], 정리 안 된 클라우드 (height 1)
srf_engine::msgs::PointCloud2 pack(const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>* colors,
                                   const std::vector<std::array<float, 3>>* viewpoints, const std::string& frame, double stamp) {
  using srf_engine::msgs::PointField;
  srf_engine::msgs::PointCloud2 cloud;
  cloud.header = {stamp, frame};
  cloud.fields = {{"x", 0, PointField::FLOAT32, 1}, {"y", 4, PointField::FLOAT32, 1}, {"z", 8, PointField::FLOAT32, 1}};
  std::uint32_t step = 12;
  if (colors != nullptr) cloud.fields.push_back({"rgb", step, PointField::FLOAT32, 1}), step += 4;
  const std::uint32_t vp_at = step;
  if (viewpoints != nullptr)
    for (const char* name : {"vp_x", "vp_y", "vp_z"}) cloud.fields.push_back({name, step, PointField::FLOAT32, 1}), step += 4;
  cloud.width = static_cast<std::uint32_t>(points.size());
  cloud.point_step = step;
  cloud.row_step = step * cloud.width;
  cloud.is_dense = true;
  cloud.data.resize(points.size() * step);
  for (std::size_t i = 0; i < points.size(); ++i) {
    std::uint8_t* p = cloud.data.data() + i * step;
    std::memcpy(p, points[i].data(), 12);
    if (colors != nullptr) {
      const auto& c = (*colors)[i];
      const std::uint32_t rgb = (std::uint32_t{c[0]} << 16) | (std::uint32_t{c[1]} << 8) | c[2];
      std::memcpy(p + 12, &rgb, 4);
    }
    if (viewpoints != nullptr) std::memcpy(p + vp_at, (*viewpoints)[i].data(), 12);
  }
  return cloud;
}
}  // namespace

PointCloudConcatenateNode::PointCloudConcatenateNode(srf_engine::Context& context, std::string name,
                                                     std::map<std::string, srf_engine::ParamValue> parameters)
    : Node(context, std::move(name), std::move(parameters)) {
  const srf_engine::msgs::rcl_interfaces::ParameterDescriptor read_only{.read_only = true};
  const std::vector<std::string> topics = declare_parameter<std::vector<std::string>>("input_topics", std::vector<std::string>{}, read_only);
  const std::string output_topic = declare_parameter<std::string>("output_topic", srf_engine::POINTS_TOPIC_NAME, read_only);
  output_frame_ = declare_parameter<std::string>("output_frame", "base_link", read_only);
  fixed_frame_ = declare_parameter<std::string>("fixed_frame", "odom", read_only);
  timeout_ = declare_parameter<double>("timeout_sec", 0.1, [](const double& v) { return v > 0.0; });
  add_viewpoint_ = declare_parameter<bool>("add_viewpoint", true);
  const double diagnostics_period = declare_parameter<double>("diagnostics_period", 1.0, [](const double& v) { return v > 0.0; }, [this](const double& period) {
    diagnostics_timer_.cancel();
    diagnostics_timer_ = create_timer(period, [this] { publish_diagnostics(); });
  });
  if (topics.empty()) throw std::invalid_argument("PointCloudConcatenateNode: input_topics 가 비었다 — 합칠 클라우드 토픽을 적는다");
  if (output_frame_.empty()) throw std::invalid_argument("PointCloudConcatenateNode: output_frame 이 비었다");

  tf_listener_ = std::make_unique<srf_tf::TransformListener>(tf_buffer_, *this);
  publisher_ = create_publisher<srf_engine::msgs::PointCloud2>(output_topic, srf_engine::QOS_SENSOR_DATA);
  for (const auto& topic : topics) inputs_.push_back(Input{topic});
  timer_ = create_timer(0.01, [this] { publish_ready(); });  // shortcut: 10 ms 마다 묶음 시간을 본다 — timeout_sec 이 10 ms 보다 작으면 그만큼 늦게 낸다
  diagnostics_timer_ = create_timer(diagnostics_period, [this] { publish_diagnostics(); });
  for (std::size_t i = 0; i < topics.size(); ++i)
    subscriptions_.push_back(subscribe<srf_engine::msgs::PointCloud2>(
        topics[i], [this, i](const srf_engine::msgs::PointCloud2& m) { on_cloud(i, m); }, srf_engine::QOS_SENSOR_DATA));
  logger().info("PointCloudConcatenateNode: %zu 입력 → %s (%s, 움직임 보정 %s)", topics.size(), output_topic.c_str(), output_frame_.c_str(),
                fixed_frame_.empty() ? "끔" : fixed_frame_.c_str());
}

PointCloudConcatenateNode::~PointCloudConcatenateNode() {
  shutdown();  // 구독 · 타이머가 아래 멤버를 더 만지지 못하게
}

void PointCloudConcatenateNode::on_cloud(std::size_t input, const srf_engine::msgs::PointCloud2& cloud) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++inputs_[input].received;
    const double stamp = cloud.header.stamp;
    if (published_stamp_ && stamp <= *published_stamp_) {
      logger().debug("PointCloudConcatenateNode: %s 시각 %.3f 은 이미 낸 %.3f 보다 이르다: 버린다", inputs_[input].topic.c_str(), stamp, *published_stamp_);
      return;
    }
    // 이 입력이 아직 없는 묶음 가운데 시각이 가장 가까운 것 (timeout_sec 안)
    Collector* best = nullptr;
    for (auto& c : collectors_)
      if (!c.clouds[input] && std::abs(c.stamp - stamp) <= timeout_.value() && (best == nullptr || std::abs(c.stamp - stamp) < std::abs(best->stamp - stamp))) best = &c;
    if (best == nullptr) {
      const auto at = std::find_if(collectors_.begin(), collectors_.end(), [stamp](const Collector& c) { return c.stamp > stamp; });
      best = &*collectors_.insert(at, Collector{stamp, now(), std::vector<std::optional<srf_engine::msgs::PointCloud2>>(inputs_.size())});
    }
    best->clouds[input] = cloud;
  }
  publish_ready();
}

void PointCloudConcatenateNode::publish_ready() {
  std::vector<srf_engine::msgs::PointCloud2> out;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const double t = now();
    while (!collectors_.empty()) {
      const Collector& c = collectors_.front();
      const bool expired = t - c.opened >= timeout_.value() || t < c.opened;  // 시계가 뒤로 갔으면 (시뮬레이터 리셋) 바로 낸다
      bool ready = true;  // 빠진 입력마다: 더 늦은 묶음에 이미 들었다 (다시 안 온다)
      for (std::size_t i = 0; i < inputs_.size() && ready; ++i)
        ready = c.clouds[i].has_value() || std::any_of(collectors_.begin() + 1, collectors_.end(), [i](const Collector& later) { return later.clouds[i].has_value(); });
      if (!ready && !expired) break;
      auto merged = merge(c, expired);
      if (!merged) break;  // TF 를 기다린다
      published_stamp_ = merged->header.stamp;
      out.push_back(std::move(*merged));
      collectors_.pop_front();
    }
  }
  for (auto& cloud : out) publisher_.publish(std::move(cloud));
}

std::optional<srf_engine::msgs::PointCloud2> PointCloudConcatenateNode::merge(const Collector& collector, bool force) {
  double reference = -1e300;
  for (const auto& cloud : collector.clouds)
    if (cloud) reference = std::max(reference, cloud->header.stamp);
  // 클라우드마다 output_frame (기준 시각) ← 자기 프레임 (자기 시각)
  std::vector<std::optional<srf_engine::msgs::Transform>> moves(inputs_.size());
  for (std::size_t i = 0; i < inputs_.size(); ++i) {
    if (!collector.clouds[i]) continue;
    const auto& c = *collector.clouds[i];
    try {
      moves[i] = fixed_frame_.empty() ? tf_buffer_.lookup_transform(output_frame_, c.header.frame_id, c.header.stamp).transform
                                      : tf_buffer_.lookup_transform(output_frame_, reference, c.header.frame_id, c.header.stamp, fixed_frame_).transform;
    } catch (const srf_tf::TransformException& e) {
      if (!force) return std::nullopt;  // TF 가 그 시각까지 아직 안 왔다: 다음 차례에 다시
      ++inputs_[i].tf_failures;
      logger().debug("PointCloudConcatenateNode: %s TF 실패: %s", inputs_[i].topic.c_str(), e.what());
    }
  }
  bool rgb = true, any_rgb = false;
  for (std::size_t i = 0; i < inputs_.size(); ++i)
    if (moves[i]) {
      const bool here = has_rgb(*collector.clouds[i]);
      rgb = rgb && here, any_rgb = any_rgb || here;
    }
  if (any_rgb && !rgb && !rgb_warned_) {
    rgb_warned_ = true;
    logger().warn("PointCloudConcatenateNode: rgb 가 있는 입력과 없는 입력이 섞였다 — 합친 클라우드에서 rgb 를 뺀다");
  }
  const bool viewpoint = add_viewpoint_.value();
  std::vector<std::array<float, 3>> points, merged, viewpoints;
  std::vector<std::array<std::uint8_t, 3>> colors, merged_colors;
  for (std::size_t i = 0; i < inputs_.size(); ++i) {
    if (!collector.clouds[i]) {
      ++inputs_[i].misses;
      continue;
    }
    if (!moves[i]) continue;
    if (!srf_engine::read_cloud(*collector.clouds[i], points, colors)) {
      logger().warn("PointCloudConcatenateNode: %s 를 읽지 못했다 (x · y · z FLOAT32 이 없거나 데이터가 모자라다)", inputs_[i].topic.c_str());
      continue;
    }
    const auto& move = *moves[i];
    const std::array<float, 3> origin{static_cast<float>(move.translation.x), static_cast<float>(move.translation.y), static_cast<float>(move.translation.z)};
    for (std::size_t k = 0; k < points.size(); ++k) {
      const auto& p = points[k];
      if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
      const auto q = srf_engine::math::apply(move, srf_engine::msgs::Vector3{p[0], p[1], p[2]});
      merged.push_back({static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z)});
      if (rgb) merged_colors.push_back(colors[k]);
      if (viewpoint) viewpoints.push_back(origin);
    }
  }
  return pack(merged, rgb ? &merged_colors : nullptr, viewpoint ? &viewpoints : nullptr, output_frame_, reference);
}

void PointCloudConcatenateNode::publish_diagnostics() {
  srf_engine::msgs::DiagnosticArray array;
  array.header.stamp = now();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const double t = now(), span = reported_at_ >= 0.0 ? t - reported_at_ : 0.0;
    reported_at_ = t;
    for (auto& in : inputs_) {
      srf_engine::msgs::DiagnosticStatus status;
      status.name = name() + ": " + in.topic;
      status.hardware_id = name();
      const std::uint64_t fresh = in.received - in.received_at_report;
      in.received_at_report = in.received;
      if (in.received == 0) status.level = 1, status.message = "no cloud yet";
      else if (fresh == 0) status.level = 1, status.message = "no cloud since the last report";
      else if (in.tf_failures > 0) status.level = 1, status.message = "TF failures";
      else status.level = 0, status.message = "ok";
      const auto add = [&](std::string key, std::string value) { status.values.push_back(srf_engine::msgs::KeyValue{std::move(key), std::move(value)}); };
      add("rate_hz", srf_engine::strings::fixed(span > 0.0 ? static_cast<double>(fresh) / span : 0.0));
      add("clouds", std::to_string(in.received));
      add("misses", std::to_string(in.misses));
      add("tf_failures", std::to_string(in.tf_failures));
      array.status.push_back(std::move(status));
    }
  }
  publish(srf_engine::DIAGNOSTICS_TOPIC_NAME, std::move(array));
}

}  // namespace srf_point_cloud_reconstruction
