// 메시 토픽 (nvblox_msgs/Mesh): 받는 쪽이 있을 때만 · 처음은 전체 (clear), 그 뒤는 바뀐 블록만 · 없어진 블록은 빈 것으로 · 비우기 · 나중에 붙은 화면은 get_mesh
#include <array>
#include <chrono>
#include <map>
#include <mutex>
#include <optional>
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

struct Viewer {  // 화면이 하는 대로 모은다 (srf_viz BlockMesh 와 같은 규칙)
  std::mutex mutex;
  std::optional<std::vector<msgs::nvblox_msgs::Mesh>> waited;  // get_mesh 의 답을 기다리는 동안 온 것
  std::map<Key, std::size_t> blocks;  // 블록 → 삼각형 수
  std::size_t messages = 0, clears = 0, last_blocks = 0;
  std::uint32_t seq = 0;
  bool gap = false;
  void take(const msgs::nvblox_msgs::Mesh& m) {
    std::lock_guard<std::mutex> lock(mutex);
    if (m.clear) waited.reset();
    if (waited) return waited->push_back(m);
    put(m);
  }
  std::size_t join(const msgs::nvblox_msgs::Mesh& whole) {  // get_mesh 의 답 → 기다리는 동안 온 것 가운데 새 것의 수
    std::lock_guard<std::mutex> lock(mutex);
    if (!waited) return 0;
    const auto later = *std::exchange(waited, std::nullopt);
    put(whole);
    std::size_t newer = 0;
    for (const auto& m : later) newer += m.seq > seq, put(m);
    return newer;
  }
  void put(const msgs::nvblox_msgs::Mesh& m) {
    if (m.clear) blocks.clear(), ++clears;
    else if (m.seq <= seq) return;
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
  const auto look = [&](bool left, int frames, const std::string& camera = "camera") {
    for (int k = 0; k < frames; ++k, stamp += 0.5) {
      io.publish("in", make_cloud(walls(left), {}, camera, stamp));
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

  // 나중에 붙은 화면: 부른 쪽만 전체를 받고, 먼저 있던 화면에는 아무것도 더 안 간다
  const std::size_t before = first.count(&Viewer::messages);
  const auto whole = io.call_service<msgs::Empty, msgs::nvblox_msgs::Mesh>("pcr/get_mesh", {});
  CHECK(whole.clear && whole.seq == first.seq);
  Viewer second;
  second.waited.emplace();
  CHECK_EQ(std::size_t{0}, second.join(whole));
  CHECK(in_parts == second.blocks);
  CHECK_EQ(before, first.count(&Viewer::messages));

  // 부르는 사이에 바뀐 것: 구독 → get_mesh → 더 새 것만. 어느 때에 불러도 먼저 있던 화면과 같아진다
  std::size_t during = 0;
  for (int turn = 0; turn < 6; ++turn) {
    Viewer late;
    late.waited.emplace();
    auto joining = io.subscribe<msgs::nvblox_msgs::Mesh>(kTopic, [&](const msgs::nvblox_msgs::Mesh& m) { late.take(m); });
    msgs::TransformStamped place = identity;  // 처음 보는 곳: 반드시 새 블록이 생긴다
    place.child_frame_id = "camera" + std::to_string(turn), place.transform.translation.y = 2.0 * (turn + 1);
    statics.send_transform(place);
    std::thread moving([&] { look(true, 12, place.child_frame_id); });
    if (turn % 3 == 0) CHECK(settles([&] { std::lock_guard<std::mutex> lock(late.mutex); return !late.waited->empty(); }));  // 답보다 먼저 온 것이 있다: 답에 이미 들어 있으면 버린다
    auto answer = io.call_service<msgs::Empty, msgs::nvblox_msgs::Mesh>("pcr/get_mesh", {});
    if (turn % 3 == 1) CHECK(settles([&] { std::lock_guard<std::mutex> lock(late.mutex); return !late.waited->empty() && late.waited->back().seq > answer.seq; }));  // 답이 오는 동안 바뀌었다
    during += late.join(answer);
    moving.join();
    CHECK(settles([&] { return !node.stats().mesh_busy && first.triangles() == node.stats().mesh_triangles && late.triangles() == node.stats().mesh_triangles; }));
    joining.cancel();
    std::scoped_lock lock(first.mutex, late.mutex);
    CHECK(!late.gap && late.blocks == first.blocks && late.seq == first.seq);
  }
  CHECK(during >= 2);
  CHECK_EQ(std::size_t{1}, first.count(&Viewer::clears));

  // 다 끊었다가 다시 붙으면 처음부터 (들고 있던 것을 비운다)
  watching.cancel();
  look(true, 4);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  CHECK((io.call_service<msgs::Empty, msgs::nvblox_msgs::Mesh>("pcr/get_mesh", {}).blocks.empty()));
  watching = io.subscribe<msgs::nvblox_msgs::Mesh>(kTopic, [&](const msgs::nvblox_msgs::Mesh& m) { first.take(m); });
  CHECK(settles([&] { return first.count(&Viewer::clears) == 2 && !node.stats().mesh_busy && first.triangles() == node.stats().mesh_triangles; }));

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
