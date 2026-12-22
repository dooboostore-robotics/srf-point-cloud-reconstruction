// 메시 토픽 (nvblox_msgs/Mesh): 받는 쪽이 있을 때만 · 처음은 전체 (clear), 그 뒤는 바뀐 블록만 · 없어진 블록은 빈 것으로 · 비우기와 resend_mesh
#include <array>
#include <chrono>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "srf_engine/cloud_io.hpp"
#include "srf_engine/context.hpp"
#include "srf_engine/node.hpp"
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"
#include "srf_tf/tf_topics.hpp"
#include "test_framework.hpp"

namespace {
using namespace srf_engine;
using Key = std::array<std::int32_t, 3>;
constexpr const char* kTopic = "point_cloud_reconstruction/mesh";

std::vector<std::array<float, 3>> walls(bool left) {  // 카메라 앞 1 m: 가운데 벽, 그리고 왼쪽에 0.7 m 로 튀어나온 상자
  std::vector<std::array<float, 3>> points;
  for (int a = -100; a <= 100; ++a)
    for (int b = -50; b <= 50; ++b) {
      const float z = left && a < -40 ? 0.7F : 1.0F;
      points.push_back({static_cast<float>(a) * 0.006F * z, static_cast<float>(b) * 0.006F * z, z});
    }
  return points;
}

struct Viewer {  // 화면이 하는 대로 모은다
  std::mutex mutex;
  std::map<Key, std::size_t> blocks;  // 블록 → 삼각형 수
  std::size_t messages = 0, clears = 0, last_blocks = 0;
  std::uint32_t seq = 0;
  bool gap = false;
  void take(const msgs::nvblox_msgs::Mesh& m) {
    std::lock_guard<std::mutex> lock(mutex);
    if (m.clear) blocks.clear(), ++clears;
    else if (m.seq != seq + 1) gap = true;
    seq = m.seq, ++messages, last_blocks = m.blocks.size();
    for (std::size_t i = 0; i < m.blocks.size(); ++i) {
      const Key key{m.block_indices[i].x, m.block_indices[i].y, m.block_indices[i].z};
      if (m.blocks[i].vertices.empty()) blocks.erase(key);
      else blocks[key] = m.blocks[i].triangles.size() / 3;
    }
  }
  std::size_t triangles() {
    std::lock_guard<std::mutex> lock(mutex);
    std::size_t n = 0;
    for (const auto& [key, count] : blocks) n += count;
    return n;
  }
  std::size_t count(std::size_t Viewer::*field) {
    std::lock_guard<std::mutex> lock(mutex);
    return this->*field;
  }
};

template <class Done>
bool settles(const Done& done) {
  for (int i = 0; i < 400; ++i) {
    if (done()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return done();
}
}  // namespace

SRF_TEST(reconstruction_sends_the_mesh_in_changed_blocks_only_to_who_listens) {
  Context context;
  srf_point_cloud_reconstruction::PointCloudReconstructionNode node(context, "pcr", {{"device", std::string("cpu")}, {"cloud_topic", std::string("in")}, {"integrate_period", 0.05}, {"odom_timeout", 0.0}});
  Node io(context, "io");
  srf_tf::StaticTransformBroadcaster statics(io);
  msgs::TransformStamped identity;
  identity.header.frame_id = "map", identity.child_frame_id = "camera", identity.transform.rotation = {0.0, 0.0, 0.0, 1.0};
  statics.send_transform(identity);
  double stamp = 1.0;
  std::uint64_t given = 0;
  const auto look = [&](bool left, int frames) {
    for (int k = 0; k < frames; ++k, stamp += 0.5) {
      io.publish("in", make_cloud(walls(left), {}, "camera", stamp));
      ++given;
      CHECK(settles([&] { return node.stats().clouds >= given; }));
    }
  };
  look(true, 6);
  CHECK_EQ(0.0, node.stats().mesh_ms);  // 아무도 안 받으면 만들지 않는다

  Viewer first;
  auto watching = io.subscribe<msgs::nvblox_msgs::Mesh>(kTopic, [&](const msgs::nvblox_msgs::Mesh& m) { first.take(m); });
  CHECK(settles([&] { return first.triangles() > 1000; }));  // 새 구름이 없어도 붙으면 전체를 받는다
  CHECK_EQ(std::size_t{1}, first.count(&Viewer::clears));
  CHECK_EQ(node.stats().mesh_triangles, first.triangles());

  const std::size_t messages = first.count(&Viewer::messages);
  look(true, 6);  // 같은 것을 보고 있다: 바뀐 블록이 거의 없다
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  CHECK_EQ(std::size_t{1}, first.count(&Viewer::clears));
  if (first.count(&Viewer::messages) > messages) CHECK(first.count(&Viewer::last_blocks) * 4 < first.blocks.size());

  look(false, 30);  // 상자를 치웠다: 그 블록들이 지워지고, 처음부터 다시 받지 않고도 노드의 메시와 같다
  CHECK(settles([&] { return !node.stats().mesh_busy && first.triangles() == node.stats().mesh_triangles; }));
  CHECK_EQ(std::size_t{1}, first.count(&Viewer::clears));
  CHECK(!first.gap);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  std::map<Key, std::size_t> in_parts;  // 바뀐 블록만 새로 만들어 온 것 — 아래에서 전체를 새로 만든 것과 견준다
  {
    std::lock_guard<std::mutex> lock(first.mutex);
    in_parts = first.blocks;
  }

  const auto resend = io.call_service<msgs::TriggerRequest, msgs::TriggerResponse>("pcr/resend_mesh", {});
  CHECK(resend.success);
  CHECK(settles([&] { return first.count(&Viewer::clears) == 2 && first.triangles() == node.stats().mesh_triangles; }));

  {
    std::lock_guard<std::mutex> lock(first.mutex);
    CHECK(in_parts == first.blocks);
  }

  CHECK((io.call_service<msgs::TriggerRequest, msgs::TriggerResponse>("pcr/reset", {}).success));
  CHECK(settles([&] { return first.triangles() == 0; }));  // 비우면 화면도 빈다
  look(true, 6);
  CHECK(settles([&] { return first.triangles() > 1000; }));
  CHECK(!first.gap);
  watching.cancel();
}

SRF_TEST(reconstruction_marks_filled_faces_and_skips_objects_when_switched_off) {
  Context context;
  srf_point_cloud_reconstruction::PointCloudReconstructionNode node(
      context, "pcr", {{"device", std::string("cpu")}, {"cloud_topic", std::string("in")}, {"integrate_period", 0.05}, {"odom_timeout", 0.0}, {"voxel_size", 0.02}, {"truncation", 0.06}, {"fill_holes", std::string("full")}, {"enable_objects", false}, {"enable_floor", false}});
  Node io(context, "io");
  srf_tf::StaticTransformBroadcaster statics(io);
  msgs::TransformStamped identity;
  identity.header.frame_id = "map", identity.child_frame_id = "camera", identity.transform.rotation = {0.0, 0.0, 0.0, 1.0};
  statics.send_transform(identity);
  std::mutex mutex;
  std::size_t seen = 0, filled = 0, objects = 0;
  auto s1 = io.subscribe<msgs::nvblox_msgs::Mesh>(kTopic, [&](const msgs::nvblox_msgs::Mesh& m) {
    std::lock_guard<std::mutex> lock(mutex);
    if (m.clear) seen = filled = 0;
    for (const auto& block : m.blocks)
      for (const auto& c : block.colors) (c.a > 0.75F ? seen : filled) += 1;
  });
  auto s2 = io.subscribe<msgs::MapMarkers>("point_cloud_reconstruction/objects", [&](const msgs::MapMarkers&) { ++objects; });
  for (int k = 0; k < 6; ++k) {
    io.publish("in", make_cloud(walls(true), {}, "camera", 1.0 + 0.5 * k));
    CHECK(settles([&] { return node.stats().clouds >= static_cast<std::uint64_t>(k + 1); }));
  }
  CHECK(settles([&] {
    std::lock_guard<std::mutex> lock(mutex);
    return seen > 500 && filled > 500;
  }));
  CHECK(node.stats().mesh_filled_triangles > 0);
  CHECK_EQ(std::size_t{0}, objects);
  CHECK_EQ(std::size_t{0}, node.stats().floor_cells);
  s1.cancel(), s2.cancel();
}
