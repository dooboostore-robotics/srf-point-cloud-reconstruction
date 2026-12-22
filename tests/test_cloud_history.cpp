// 고친 자세로 다시 쌓기: CloudHistory (자세 옮기기 · 솎기), TsdfView::pack, 그리고 노드가 map_path 를 받아 옛 표면을 옮기는지
#include <chrono>
#include <cmath>
#include <mutex>
#include <thread>
#include <vector>

#include "srf_engine/cloud_io.hpp"
#include "srf_engine/context.hpp"
#include "srf_engine/math.hpp"
#include "srf_engine/node.hpp"
#include "srf_point_cloud_reconstruction/cloud_history.hpp"
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"
#include "srf_tf/tf_topics.hpp"
#include "test_framework.hpp"

namespace {
using namespace srf_engine;
using srf_point_cloud_reconstruction::CloudHistory;

msgs::Transform at(double x, double y, double yaw = 0.0) {
  msgs::Transform t;
  t.translation = {x, y, 0.0}, t.rotation = math::from_yaw(yaw);
  return t;
}
CloudHistory::Shot shot(double stamp, double x) {  // odom 에서 x 로 걸었다, 카메라는 base 앞 0.1 m, map = odom
  CloudHistory::Shot s;
  s.stamp = stamp, s.odom_from_base = at(x, 0.0), s.map_from_cloud = at(x + 0.1, 0.0);
  s.views.emplace_back(math::kIdentity, std::vector<std::uint8_t>(1000));
  return s;
}
msgs::PoseStamped pose(double stamp, double x, double y, double yaw = 0.0) {
  msgs::PoseStamped p;
  p.header.stamp = stamp, p.pose.position = {x, y, 0.0}, p.pose.orientation = math::from_yaw(yaw);
  return p;
}
}  // namespace

SRF_TEST(cloud_history_moves_every_shot_with_the_keyframes_around_it) {
  CloudHistory history;
  for (int i = 0; i <= 10; ++i) history.add(shot(i, i), 1'000'000);
  CHECK(!history.moved());
  msgs::Path path;
  path.header.stamp = 8.5;
  path.poses = {pose(0, 0, 0), pose(4, 4, 0), pose(8, 8, 1.0, 0.5)};  // 뒤쪽만 옆으로 1 m · 0.5 rad
  CHECK(history.correct(path));
  CHECK(history.moved());
  CHECK_NEAR(2.1, history.corrected(2).translation.x, 1e-9);
  CHECK_NEAR(0.0, history.corrected(2).translation.y, 1e-9);
  CHECK_NEAR(8.0 + 0.1 * std::cos(0.5), history.corrected(8).translation.x, 1e-9);  // 카메라의 붙은 자리도 base 와 같이 돈다
  CHECK_NEAR(1.0 + 0.1 * std::sin(0.5), history.corrected(8).translation.y, 1e-9);
  const double middle = history.corrected(6).translation.y;  // keyframe 사이: 앞뒤 고침 사이
  CHECK(middle > 0.0 && middle < 1.0);
  CHECK_NEAR(0.0, history.corrected(9).translation.y, 1e-9);  // 고친 때 (8.5) 뒤의 장은 이미 고친 자세로 쌓았다
  history.settle();
  CHECK(!history.moved());
  CHECK_NEAR(1.0 + 0.1 * std::sin(0.5), history.shots()[8].map_from_cloud.translation.y, 1e-9);
  path.poses = {pose(100, 0, 0)};  // 다른 지도의 자세
  CHECK(!history.correct(path));
}

SRF_TEST(cloud_history_thins_what_moved_least_and_keeps_the_whole_walk) {
  CloudHistory history;
  for (int i = 0; i < 1000; ++i) history.add(shot(i, i < 500 ? 0.1 * i : 50.0), 200'000);  // 50 m 를 걷고 서 있다
  CHECK(history.bytes() <= 200'000);
  CHECK(history.shots().size() > 50);
  CHECK_NEAR(0.1, history.shots().front().map_from_cloud.translation.x, 1e-9);
  CHECK(history.shots().back().map_from_cloud.translation.x > 48.0);
  for (std::size_t i = 1; i < history.shots().size(); ++i) CHECK(history.shots()[i].map_from_cloud.translation.x - history.shots()[i - 1].map_from_cloud.translation.x < 1.5);  // 빈 구간이 없다
}

SRF_TEST(tsdf_view_survives_packing) {
  srf_point_cloud_reconstruction::TsdfOptions options;
  options.device = "cpu";
  const srf_point_cloud_reconstruction::TsdfMap map(options);
  std::vector<std::array<float, 3>> points;
  std::vector<std::array<std::uint8_t, 3>> colors;
  for (int a = -60; a <= 60; ++a)
    for (int b = -40; b <= 40; ++b) points.push_back({a * 0.01F, b * 0.01F, 1.5F + 0.005F * static_cast<float>(a)}), colors.push_back({static_cast<std::uint8_t>(a + 100), 7, 9});
  const auto view = map.view(points, colors);
  const auto back = srf_point_cloud_reconstruction::TsdfView::unpack(view.pack());
  CHECK_EQ(view.points.size(), back.points.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < view.points.size() && i < back.points.size(); ++i) {
    CHECK_EQ(view.points[i][2] > 0.0F, back.points[i][2] > 0.0F);
    for (std::size_t k = 0; k < 3; ++k) worst = std::max(worst, static_cast<double>(std::abs(view.points[i][k] - back.points[i][k])));
    CHECK(view.colors[i] == back.colors[i]);
  }
  CHECK(worst < 0.0015);
  CHECK(srf_point_cloud_reconstruction::TsdfView::unpack({}).points.empty());
}

SRF_TEST(reconstruction_rebuilds_the_surface_when_the_path_is_corrected) {
  for (const bool enabled : {true, false}) {
    Context context;
    srf_point_cloud_reconstruction::PointCloudReconstructionNode node(context, "pcr", {{"device", std::string("cpu")}, {"cloud_topic", std::string("in")}, {"integrate_period", 0.05}, {"enable_reintegration", enabled}});
    Node io(context, "io");
    srf_tf::TransformBroadcaster tf(io);
    std::mutex mutex;
    std::vector<std::array<float, 3>> surface;
    auto sub = io.subscribe<msgs::PointCloud2>("map_surface", [&](const msgs::PointCloud2& m) {
      std::vector<std::array<float, 3>> p;
      std::vector<std::array<std::uint8_t, 3>> c;
      if (!read_cloud(m, p, c)) return;
      std::lock_guard<std::mutex> lock(mutex);
      surface = std::move(p);
    });
    std::vector<std::array<float, 3>> points;  // 카메라 앞 (z) 1 m 의 벽
    for (int a = -50; a <= 50; ++a)
      for (int b = -50; b <= 50; ++b) points.push_back({a * 0.006F, b * 0.006F, 1.0F});
    for (int k = 0; k < 6; ++k) {
      const double stamp = 1.0 + 0.1 * k;
      msgs::TransformStamped a, b, c;
      a.header = {stamp, "map"}, a.child_frame_id = "odom", b.header = {stamp, "odom"}, b.child_frame_id = "base_footprint", c.header = {stamp, "base_footprint"}, c.child_frame_id = "camera";
      tf.send_transform({a, b, c});
      io.publish("in", make_cloud(points, {}, "camera", stamp));
      for (int wait = 0; wait < 250 && node.stats().clouds < static_cast<std::uint64_t>(k + 1); ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK_EQ(std::uint64_t{6}, node.stats().clouds);
    CHECK_EQ(std::size_t{enabled ? 6U : 0U}, node.stats().history_shots);
    msgs::Path path;
    path.header = {2.0, "map"};
    for (int k = 0; k < 6; ++k) path.poses.push_back(pose(1.0 + 0.1 * k, 0.5, 0.0));  // 모두 옆으로 0.5 m 였다
    io.publish("map_path", path, QOS_LATCHED);
    for (int wait = 0; wait < (enabled ? 250 : 25) && node.stats().reintegrations == 0; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_EQ(std::uint64_t{enabled ? 1U : 0U}, node.stats().reintegrations);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::lock_guard<std::mutex> lock(mutex);
    CHECK(surface.size() > 1000);
    const float shift = enabled ? 0.5F : 0.0F;
    for (const auto& p : surface) CHECK(p[0] > shift - 0.32F && p[0] < shift + 0.32F);  // 옛 자리에 남은 것이 없다
  }
}
