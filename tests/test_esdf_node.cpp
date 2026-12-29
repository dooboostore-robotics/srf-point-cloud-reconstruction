// EsdfNode: 구름 + TF → 상자 안 칸마다 거리 (못 본 칸은 못 봤다고)
#include <chrono>
#include <cmath>
#include <functional>
#include <thread>

#include "srf_engine/context.hpp"
#include "srf_point_cloud_reconstruction/cloud_io.hpp"
#include "srf_point_cloud_reconstruction/nodes/esdf_node.hpp"
#include "test_framework.hpp"

SRF_TEST(esdf_node_answers_free_occupied_and_unobserved) {
  namespace srf_msgs = srf_engine::msgs::srf_msgs;
  srf_engine::Context context;
  srf_point_cloud_reconstruction::EsdfNode node(context, "esdf", {{"device", std::string("cpu")}});
  srf_engine::Node world(context, "world");
  srf_tf::StaticTransformBroadcaster tf(world);
  tf.send_transform(srf_engine::msgs::TransformStamped{{0.0, "odom"}, "camera", {{1.0, 0.0, 0.0}, {}}});  // 카메라가 x 1 m 에서 z 쪽을 본다
  srf_msgs::EsdfAndGradientsRequest request;
  request.frame_id = "odom", request.aabb_min_m = {0.98, -0.02, 0.0}, request.aabb_size_m = {0.04, 0.06, 0.9};
  const auto ask = [&] { return world.call_service<srf_msgs::EsdfAndGradientsRequest, srf_msgs::EsdfAndGradientsResponse>("esdf/get_esdf_and_gradient", request); };
  CHECK(!ask().success);  // 아직 본 것이 없다
  std::vector<std::array<float, 3>> wall;
  for (int i = -60; i <= 60; ++i)
    for (int j = -60; j <= 60; ++j) wall.push_back({static_cast<float>(i) * 0.005F, static_cast<float>(j) * 0.005F, 0.6F});
  const std::vector<std::array<std::uint8_t, 3>> colors(wall.size());
  srf_msgs::EsdfAndGradientsResponse out;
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

// 켜고 끄기 · 제 몸 빼기 · 멀어진 칸 잊기
SRF_TEST(esdf_node_switches_filters_its_body_and_forgets_what_is_far) {
  namespace srf_msgs = srf_engine::msgs::srf_msgs;
  for (const std::string device : {"cpu", "auto"}) {
    srf_engine::Context context;
    srf_point_cloud_reconstruction::EsdfNode node(context, "esdf", {{"device", device}, {"enable_esdf", false}, {"self_filter_padding", 0.02}, {"map_clearing_radius_m", 2.0}});
    srf_engine::Node world(context, "world");
    srf_tf::StaticTransformBroadcaster still(world);
    srf_tf::TransformBroadcaster tf(world);
    still.send_transform(srf_engine::msgs::TransformStamped{{0.0, "camera"}, "hand", {{0.0, 0.0, 0.3}, {}}});
    const auto ask = [&](double x, double z) {  // (x, 0, z) 칸 하나까지의 거리. 답이 없으면 1000
      srf_msgs::EsdfAndGradientsRequest request;
      request.frame_id = "odom", request.aabb_min_m = {x, 0.0, z}, request.aabb_size_m = {0.01, 0.01, 0.01};
      const auto out = world.call_service<srf_msgs::EsdfAndGradientsRequest, srf_msgs::EsdfAndGradientsResponse>("esdf/get_esdf_and_gradient", request);
      return out.success ? out.esdf_and_gradients.data.at(0) : 1000.0F;
    };
    std::vector<std::array<float, 3>> points;  // 벽 (0.6 m) 과 그 앞의 손 (0.3 m)
    for (int i = -60; i <= 60; ++i)
      for (int j = -60; j <= 60; ++j) {
        const bool hand = std::abs(i) <= 16 && std::abs(j) <= 16;
        points.push_back({static_cast<float>(i) * (hand ? 0.0025F : 0.005F), static_cast<float>(j) * (hand ? 0.0025F : 0.005F), hand ? 0.3F : 0.6F});
      }
    const std::vector<std::array<std::uint8_t, 3>> colors(points.size());
    double stamp = 10.0;
    const auto look = [&](double x, int times) {
      for (int k = 0; k < times; ++k) {
        stamp += 0.3;
        tf.send_transform(srf_engine::msgs::TransformStamped{{stamp, "odom"}, "camera", {{x, 0.0, 0.0}, {}}});
        world.publish("points", srf_point_cloud_reconstruction::make_cloud(points, colors, "camera", stamp), srf_engine::QOS_SENSOR_DATA);
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
      }
    };
    // 구름은 다른 스레드가 쌓는다: 답이 그렇게 될 때까지 (10 초) 계속 보인다
    const auto until = [&](double x, const std::function<bool()>& done) {
      for (int k = 0; k < 250 && !done(); ++k) look(x, 1);
      return done();
    };
    look(0.0, 5);
    CHECK_EQ(1000.0F, ask(0.2, 0.6));  // 꺼져 있다
    context.parameters().set("esdf", "enable_esdf", true);
    look(0.0, 5);
    CHECK_EQ(1000.0F, ask(0.2, 0.6));  // 몸을 모르면 쌓지 않는다
    world.publish("robot_description", srf_engine::msgs::String{R"(<robot name="r"><link name="hand"><collision><geometry><box size="0.1 0.1 0.04"/></geometry></collision></link></robot>)"}, srf_engine::QOS_LATCHED);
    CHECK(until(0.0, [&] { return std::abs(ask(0.2, 0.6)) < 0.01F; }));  // 벽
    CHECK_EQ(-1000.0F, ask(0.0, 0.3));       // 손은 물체가 아니고, 가려진 곳은 못 본 곳이다
    CHECK(ask(0.15, 0.4) > 0.0F);            // 벽 앞은 빈 곳
    for (double x = 0.5; x <= 3.0; x += 0.5) look(x, 4);
    CHECK(until(3.0, [&] { return std::abs(ask(3.2, 0.6)) < 0.01F && ask(0.2, 0.6) == -1000.0F; }));  // 2 m 넘게 멀어진 벽은 잊고
    CHECK_EQ(-1000.0F, ask(0.15, 0.4));      // 비었던 곳도 잊는다
    context.parameters().set("esdf", "enable_esdf", false);
    CHECK_EQ(1000.0F, ask(3.2, 0.6));
    context.parameters().set("esdf", "enable_esdf", true);
    CHECK_EQ(1000.0F, ask(3.2, 0.6));        // 다시 켜면 빈 지도에서
  }
}
