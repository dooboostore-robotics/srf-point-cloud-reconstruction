// EsdfNode: 구름 + TF → 상자 안 칸마다 거리 (못 본 칸은 못 봤다고)
#include <chrono>
#include <cmath>
#include <thread>

#include "srf_engine/context.hpp"
#include "srf_point_cloud_reconstruction/cloud_io.hpp"
#include "srf_point_cloud_reconstruction/nodes/esdf_node.hpp"
#include "test_framework.hpp"

SRF_TEST(esdf_node_answers_free_occupied_and_unobserved) {
  namespace nvblox = srf_engine::msgs::nvblox_msgs;
  srf_engine::Context context;
  srf_point_cloud_reconstruction::EsdfNode node(context, "esdf", {{"device", std::string("cpu")}});
  srf_engine::Node world(context, "world");
  srf_tf::StaticTransformBroadcaster tf(world);
  tf.send_transform(srf_engine::msgs::TransformStamped{{0.0, "odom"}, "camera", {{1.0, 0.0, 0.0}, {}}});  // 카메라가 x 1 m 에서 z 쪽을 본다
  nvblox::EsdfAndGradientsRequest request;
  request.frame_id = "odom", request.aabb_min_m = {0.98, -0.02, 0.0}, request.aabb_size_m = {0.04, 0.06, 0.9};
  const auto ask = [&] { return world.call_service<nvblox::EsdfAndGradientsRequest, nvblox::EsdfAndGradientsResponse>("esdf/get_esdf_and_gradient", request); };
  CHECK(!ask().success);  // 아직 본 것이 없다
  std::vector<std::array<float, 3>> wall;
  for (int i = -60; i <= 60; ++i)
    for (int j = -60; j <= 60; ++j) wall.push_back({static_cast<float>(i) * 0.005F, static_cast<float>(j) * 0.005F, 0.6F});
  const std::vector<std::array<std::uint8_t, 3>> colors(wall.size());
  nvblox::EsdfAndGradientsResponse out;
  for (int k = 0; k < 40; ++k) {
    world.publish("points", srf_point_cloud_reconstruction::make_cloud(wall, colors, "camera", 10.0 + 0.3 * k), srf_engine::QOS_SENSOR_DATA);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    out = ask();
    if (out.success && out.header.stamp > 11.0) break;
  }
  CHECK(out.success);
  CHECK_EQ(std::string("odom"), out.header.frame_id);
  const auto& a = out.esdf_and_gradients;
  CHECK(a.dim.size() == 3 && a.dim[0].size == 4 && a.dim[1].size == 6 && a.dim[2].size == 90);
  const auto at = [&](std::size_t z) { return a.data[2 * a.dim[1].stride + 2 * a.dim[2].stride + z]; };
  CHECK(std::abs(at(30) - 0.29F) < 0.02F);  // 벽까지
  CHECK(at(61) < 0.0F && at(61) > -0.1F);   // 벽
  CHECK_EQ(-1000.0F, at(80));               // 벽 뒤는 못 봤다
  request.frame_id = "map";
  CHECK(!ask().success);  // 다른 좌표계로 물으면 답하지 않는다
}
