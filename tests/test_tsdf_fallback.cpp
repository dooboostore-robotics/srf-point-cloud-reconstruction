// GPU 가 도중에 실패할 때: 메모리만 모자라면 (읽기는 된다) 지도를 cpu 로 옮기고, 장치가 죽었으면 노드가 갖고 있던 장으로 다시 쌓는다
#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "srf_engine/cloud_io.hpp"
#include "srf_engine/context.hpp"
#include "srf_engine/math.hpp"
#include "srf_engine/node.hpp"
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"
#include "srf_tf/tf_topics.hpp"
#include "test_framework.hpp"
#include "tsdf_backend.hpp"

namespace {
using namespace srf_engine;
using namespace srf_point_cloud_reconstruction;
using Points = std::vector<std::array<float, 3>>;

enum Trouble { kFine, kNoRoomToGrow, kNoRoomToIntegrate, kNoRoomForSurface, kDead };
std::atomic<int> trouble{kFine};
std::atomic<int> made{0};  // 만든 장치 수

// cpu 로 셈하는 가짜 GPU. 진짜처럼: 새 슬롯은 reset 하기 전까지 쓰레기고, 늘리지 못한 슬롯은 읽을 수 없다
class FakeGpu final : public tsdf::TsdfBackend {
 public:
  std::string name() const override { return "fake gpu"; }
  void resize(int slots) override { fail(kNoRoomToGrow), cpu_->resize(slots), slots_ = slots; }
  void reset(const std::vector<int>& slots) override { fail(kDead), cpu_->reset(slots), clean_.insert(slots.begin(), slots.end()); }
  void integrate(const tsdf::TsdfFrame& frame, const std::vector<int>& slots, const std::vector<std::array<int, 3>>& blocks, std::vector<std::uint8_t>& empty) override {
    fail(kNoRoomToIntegrate), cpu_->integrate(frame, slots, blocks, empty);
  }
  void decay(float factor, int slots) override { fail(kDead), cpu_->decay(factor, slots); }
  void read(const std::vector<int>& slots, std::vector<float>& out) override {
    fail(kDead);
    for (const int slot : slots)
      if (slot >= slots_) throw std::runtime_error("없는 슬롯을 읽었다");
    cpu_->read(slots, out);
    for (std::size_t i = 0; i < slots.size(); ++i)
      if (clean_.count(slots[i]) == 0) std::fill_n(out.begin() + static_cast<std::ptrdiff_t>(i * tsdf::kBlockVoxels * tsdf::kVoxelFloats), tsdf::kBlockVoxels * tsdf::kVoxelFloats, 7.0F);
  }
  TsdfSurface surface(const std::vector<int>& slots, const std::vector<std::array<int, 3>>& blocks, float min_weight, float voxel_size) override {
    return fail(kNoRoomForSurface), cpu_->surface(slots, blocks, min_weight, voxel_size);
  }

 private:
  static void fail(int kind) {
    if (trouble == kind || trouble == kDead) throw std::runtime_error("CL_MEM_OBJECT_ALLOCATION_FAILURE");
  }
  std::unique_ptr<tsdf::TsdfBackend> cpu_ = tsdf::make_cpu_backend();
  std::set<int> clean_;
  int slots_ = 0;
};

struct FakeGpus {  // 이것이 있는 동안 새 TsdfMap 은 가짜 GPU 를 쓴다
  FakeGpus() { trouble = kFine, made = 0, tsdf::backend_for_tests = [] { return ++made, std::make_unique<FakeGpu>(); }; }
  ~FakeGpus() { tsdf::backend_for_tests = nullptr; }
};

Points wall(double half) {  // 카메라 앞 (z) 1 m
  Points points;
  for (double a = -half; a <= half; a += 0.006)
    for (double b = -0.3; b <= 0.3; b += 0.006) points.push_back({static_cast<float>(a), static_cast<float>(b), 1.0F});
  return points;
}
msgs::Transform beside(double x) {
  msgs::Transform t;
  t.translation = {x, 0.0, 0.0}, t.rotation = {0.0, 0.0, 0.0, 1.0};
  return t;
}
std::map<std::array<int, 3>, std::vector<float>> cells(const TsdfMap& map) {
  std::map<std::array<int, 3>, std::vector<float>> out;
  const auto voxels = map.voxels();
  constexpr std::ptrdiff_t kEach = tsdf::kBlockVoxels * tsdf::kVoxelFloats;
  for (std::size_t i = 0; i < voxels.blocks.size(); ++i) out[voxels.blocks[i]].assign(voxels.data.begin() + static_cast<std::ptrdiff_t>(i) * kEach, voxels.data.begin() + static_cast<std::ptrdiff_t>(i + 1) * kEach);
  return out;
}
Points sorted(TsdfSurface surface) {
  std::sort(surface.positions.begin(), surface.positions.end());
  return surface.positions;
}
template <class Done>
bool settles(const Done& done) {
  for (int i = 0; i < 250 && !done(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  return done();
}
}  // namespace

SRF_TEST(tsdf_map_moves_to_the_cpu_with_everything_it_had) {
  for (const int kind : {kNoRoomToGrow, kNoRoomToIntegrate, kNoRoomForSurface}) {
    TsdfOptions options;
    options.device = "cpu", options.decay_half_life = 5.0;
    TsdfMap plain(options);  // 탈이 없었을 때
    const FakeGpus gpus;
    options.device = "auto";
    TsdfMap map(options);
    const auto points = wall(0.6);
    for (int i = 0; i < 40; ++i) {  // 옆으로 16 m: 블록이 1024 개를 넘어 도중에 늘린다
      if (i == 8) trouble = kind;
      tsdf::backend_for_tests = nullptr;
      plain.integrate(points, {}, beside(0.4 * i), 0.2 * i);
      map.integrate(points, {}, beside(0.4 * i), 0.2 * i);
      if (kind == kNoRoomForSurface && i == 8) CHECK(sorted(map.surface()) == sorted(plain.surface()));  // 못 낸 표면을 빈 것으로 주지 않는다
    }
    CHECK(plain.blocks() > 1024);
    CHECK(map.backend_name().starts_with("cpu"));
    CHECK(cells(map) == cells(plain));  // 실패한 그 장까지 칸 값이 하나도 다르지 않다
    CHECK(map.fault().find("ALLOCATION_FAILURE") != std::string::npos);
    CHECK(!map.lost());
  }
}

SRF_TEST(tsdf_map_says_when_a_dead_device_took_the_map) {
  const FakeGpus gpus;
  TsdfMap map;
  map.integrate(wall(0.3), {}, beside(0.0), 0.0);
  const auto before = map.revision();
  trouble = kDead;
  CHECK(map.voxels().blocks.empty());
  CHECK(map.lost());  // 읽지 못한 그때 안다
  map.found();
  for (const double stamp : {0.2, 0.4}) map.integrate(wall(0.3), {}, beside(2.0), stamp);  // 두 장은 봐야 표면이 보인다
  CHECK(map.lost());
  map.found();
  CHECK(!map.lost() && map.backend_name().starts_with("cpu"));
  CHECK(!map.changed_since(before).empty());  // 없어진 블록도 바뀐 것이다
  const auto surface = map.surface();
  CHECK(surface.positions.size() > 500);  // 실패한 그 장부터 다시 쌓는다
  for (const auto& p : surface.positions) CHECK(p[0] > 1.0F);
}

SRF_TEST(reconstruction_keeps_the_3d_map_when_the_gpu_fails) {
  struct Case {
    int kind;
    bool history;
  };
  for (const auto& [kind, with_history] : {Case{kNoRoomToIntegrate, true}, Case{kDead, true}, Case{kDead, false}}) {
    const FakeGpus gpus;
    Context context;
    PointCloudReconstructionNode node(context, "pcr", {{"cloud_topic", std::string("in")}, {"integrate_period", 0.05}, {"enable_reintegration", with_history}, {"node_diagnostics_period", 0.1}});
    Node io(context, "io");
    srf_tf::TransformBroadcaster tf(io);
    std::mutex mutex;
    double low = 0.0, lowest_after = -10.0;  // 표면의 왼쪽 끝: 마지막 것 · 탈이 난 뒤의 가장 나쁜 것
    int level = 0;
    std::string message;
    auto surfaces = io.subscribe<msgs::PointCloud2>("map_surface", [&](const msgs::PointCloud2& m) {
      Points p;
      std::vector<std::array<std::uint8_t, 3>> c;
      std::lock_guard<std::mutex> lock(mutex);
      low = read_cloud(m, p, c) && !p.empty() ? (*std::min_element(p.begin(), p.end()))[0] : 10.0;
      if (trouble != kFine) lowest_after = std::max(lowest_after, low);
    });
    auto diagnostics = io.subscribe<msgs::DiagnosticArray>(DIAGNOSTICS_TOPIC_NAME, [&](const msgs::DiagnosticArray& m) {
      std::lock_guard<std::mutex> lock(mutex);
      for (const auto& status : m.status)
        if (status.name == "pcr: 3D map") level = status.level, message = status.message;
    });
    const auto points = wall(0.3);
    int sent = 0;
    const auto look = [&](double x) {
      const double stamp = 1.0 + 1.1 * sent;  // 장마다 표면을 낸다
      msgs::TransformStamped a, b, c;
      a.header = {stamp, "map"}, a.child_frame_id = "odom", b.header = {stamp, "odom"}, b.child_frame_id = "base_footprint", b.transform = beside(x), c.header = {stamp, "base_footprint"}, c.child_frame_id = "camera";
      tf.send_transform({a, b, c});
      io.publish("in", make_cloud(points, {}, "camera", stamp));
      ++sent;
      CHECK(settles([&] { return node.stats().clouds >= static_cast<std::uint64_t>(sent); }));
    };
    for (int k = 0; k < 60; ++k) look(0.03 * std::max(0, k - 1));  // 처음 자리는 두 번: 표면으로 보이게. 여러 장이라 다시 쌓는 사이에 새 구름이 온다
    CHECK(settles([&] { std::lock_guard<std::mutex> lock(mutex); return low < -0.25 && level == 0 && message == "ok"; }));
    trouble = kind;
    for (int k = 10; k < 14; ++k) look(0.2 * k);
    CHECK(settles([&] { return !node.stats().reintegrating; }));
    if (with_history) {
      CHECK(settles([&] { return node.stats().device.starts_with("cpu"); }));
      CHECK(settles([&] { std::lock_guard<std::mutex> lock(mutex); return level == 1 && message.find("now on the cpu: ") == 0; }));
      std::lock_guard<std::mutex> lock(mutex);
      CHECK(low < -0.25 && lowest_after < -0.25);  // 처음 본 왼쪽 끝이 그대로 있고, 도중에도 모자란 지도를 낸 적이 없다
      CHECK_EQ(std::uint64_t{kind == kDead ? 1U : 0U}, node.stats().reintegrations);
    } else {
      CHECK(settles([&] { std::lock_guard<std::mutex> lock(mutex); return level == 1 && message.find("is lost") != std::string::npos; }));
      std::lock_guard<std::mutex> lock(mutex);
      CHECK(low > 1.0);
      CHECK(message.find("ALLOCATION_FAILURE") != std::string::npos);
    }
    CHECK(made <= 2);  // 죽은 장치를 끝없이 다시 켜지 않는다
    surfaces.cancel(), diagnostics.cancel();
  }
}
