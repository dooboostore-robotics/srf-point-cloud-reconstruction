// PointCloudReconstructionNode + 카메라 여럿을 합친 구름 (vp_*): base_link 의 구름이라도 센서마다 그 자리에서 쌓아 양쪽 벽이 다 표면이 되고,
//   내는 points 에 vp 필드가 남는다 (cartographer 가 센서마다 빈 칸 광선을 긋는다)
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

#include "srf_engine/cloud_io.hpp"
#include "srf_engine/context.hpp"
#include "srf_engine/node.hpp"
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"
#include "srf_tf/tf_topics.hpp"
#include "test_framework.hpp"

// 표면을 내느라 밀려도 points (위치 추정이 받는 것) 는 장마다 나가고, TSDF 에는 모든 장이 쌓인다. 표면은 걸린 시간의 2 배마다만 내고, 구름이 끊기면 마지막 장까지 담아 낸다
SRF_TEST(reconstruction_keeps_every_cloud_while_the_surface_is_behind) {
  using namespace srf_engine;
  Context context;
  srf_point_cloud_reconstruction::PointCloudReconstructionNode node(context, "pcr", {{"device", std::string("cpu")}, {"cloud_topic", std::string("in")}, {"odom_timeout", 0.0}, {"integrate_period", 0.1}});
  Node io(context, "io");
  srf_tf::StaticTransformBroadcaster statics(io);
  msgs::TransformStamped identity;
  identity.header.frame_id = "map", identity.child_frame_id = "camera", identity.transform.rotation = {0.0, 0.0, 0.0, 1.0};
  statics.send_transform(identity);
  std::vector<double> out;  // points 를 내는 스레드만 쓴다 — wait_points 뒤에 읽는다
  auto sub = io.subscribe<msgs::PointCloud2>("points", [&](const msgs::PointCloud2& m) { out.push_back(m.header.stamp); });
  std::mutex mutex;
  std::vector<double> surfaces;
  Node slow(context, "slow");  // 한 노드의 콜백은 차례로 돈다: 아래의 0.8 초가 위의 points 를 막지 않게 따로
  auto sub2 = slow.subscribe<msgs::PointCloud2>("map_surface", [&](const msgs::PointCloud2& m) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      surfaces.push_back(m.header.stamp);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(800));  // 표면 한 번이 0.8 초 (inline 실행기라 내는 쪽이 기다린다): 다음은 1.6 초 뒤 (적어도 1 초라는 바닥보다 길게)
  });
  std::vector<std::array<float, 3>> points;
  for (int a = -50; a <= 50; ++a)
    for (int b = -50; b <= 50; ++b) points.push_back({a * 0.006F, b * 0.006F, 1.0F});
  for (int k = 0; k < 24; ++k) {
    io.publish("in", make_cloud(points, {}, "camera", 1.0 + 0.2 * k));
    CHECK(node.wait_points(5.0));
    CHECK_EQ(static_cast<std::size_t>(k + 1), out.size());
  }
  CHECK_EQ(std::uint64_t{0}, node.stats().points_skipped);
  const auto last = [&] {
    std::lock_guard<std::mutex> lock(mutex);
    return surfaces.empty() ? 0.0 : surfaces.back();
  };
  for (int i = 0; i < 500 && last() < 5.6 - 1e-6; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK_EQ(std::uint64_t{24}, node.stats().clouds);
  CHECK_EQ(std::uint64_t{0}, node.stats().tsdf_skipped);
  std::lock_guard<std::mutex> lock(mutex);
  CHECK(surfaces.size() >= 3);
  if (!surfaces.empty()) CHECK_NEAR(5.6, surfaces.back(), 1e-6);
  for (std::size_t i = 1; i + 1 < surfaces.size(); ++i) CHECK(surfaces[i] - surfaces[i - 1] >= 1.6 - 1e-6);  // 마지막 (구름이 끊겨 낸 것) 은 빼고
}

SRF_TEST(reconstruction_integrates_each_viewpoint_of_a_merged_cloud) {
  using namespace srf_engine;
  Context context;
  srf_point_cloud_reconstruction::PointCloudReconstructionNode node(
      context, "pcr", {{"device", std::string("cpu")}, {"cloud_topic", std::string("merged")}, {"integrate_period", 0.05}, {"smooth", std::int64_t{0}}});
  Node io(context, "io");
  srf_tf::StaticTransformBroadcaster statics(io);
  msgs::TransformStamped identity;
  identity.header.frame_id = "map", identity.child_frame_id = "base_link", identity.transform.rotation = {0.0, 0.0, 0.0, 1.0};
  statics.send_transform(identity);
  std::mutex mutex;
  std::vector<std::array<float, 3>> surface;
  bool points_have_vp = false;
  auto s1 = io.subscribe<msgs::PointCloud2>("map_surface", [&](const msgs::PointCloud2& m) {
    std::vector<std::array<float, 3>> p;
    std::vector<std::array<std::uint8_t, 3>> c;
    if (!read_cloud(m, p, c)) return;
    std::lock_guard<std::mutex> lock(mutex);
    surface = std::move(p);
  });
  auto s2 = io.subscribe<msgs::PointCloud2>("points", [&](const msgs::PointCloud2& m) {
    std::vector<std::array<float, 3>> vp;
    std::lock_guard<std::mutex> lock(mutex);
    points_have_vp = read_viewpoints(m, vp);
  });
  // 몸 앞 1 m 의 벽 (앞 카메라 (0.1, 0, 0) 가 봤다) 과 뒤 1 m 의 벽 (뒤 카메라 (−0.1, 0, 0)), 둘 다 base_link 좌표 — x 앞 · z 위
  std::vector<std::array<float, 3>> points, viewpoints;
  for (int a = -100; a <= 100; ++a)
    for (int b = -60; b <= 60; ++b)
      for (const float side : {1.0F, -1.0F}) {
        points.push_back({1.0F * side, a * 0.003F, b * 0.003F});
        viewpoints.push_back({0.1F * side, 0.0F, 0.0F});
      }
  for (int k = 0; k < 6; ++k) {
    auto cloud = make_cloud(points, {}, "base_link", 1.0 + 0.1 * k);
    add_viewpoints(cloud, viewpoints);
    io.publish("merged", cloud);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
  }
  std::size_t front = 0, back = 0;
  bool vp = false;
  for (int wait = 0; wait < 40 && (front < 100 || back < 100); ++wait) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::lock_guard<std::mutex> lock(mutex);
    front = back = 0;
    for (const auto& p : surface) front += std::abs(p[0] - 1.0F) < 0.02F, back += std::abs(p[0] + 1.0F) < 0.02F;
    vp = points_have_vp;
  }
  std::printf("       표면 점: 앞 벽 %zu · 뒤 벽 %zu (전체 %zu, 쌓은 장 %llu)\n", front, back, surface.size(), static_cast<unsigned long long>(node.stats().clouds));
  CHECK(front > 100);
  CHECK(back > 100);
  CHECK(vp);
}
