// TSDF 칸 계산 — CPU (스레드 여러 개). 칸 하나의 식 update_voxel 은 tsdf_opencl.cpp 커널과 같다: 하나를 고치면 둘 다.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <thread>

#include "tsdf_backend.hpp"

namespace srf_point_cloud_reconstruction::tsdf {
namespace {

// 칸 하나 (v: float 9 개) 를 이 장으로 갱신. c = 칸 중심 (map)
void update_voxel(float* v, float cx, float cy, float cz, const TsdfFrame& f) {
  const float* m = f.camera_from_map;
  const float qx = m[0] * cx + m[1] * cy + m[2] * cz + m[3];
  const float qy = m[4] * cx + m[5] * cy + m[6] * cz + m[7];
  const float qz = m[8] * cx + m[9] * cy + m[10] * cz + m[11];
  if (qz <= 0.05F) return;  // 카메라 뒤 · 너무 가까움
  const int col = static_cast<int>(std::floor((qx / qz - f.u0) / f.step));
  const int row = static_cast<int>(std::floor((qy / qz - f.v0) / f.step));
  if (col < 0 || row < 0 || col >= f.cols || row >= f.rows) return;  // 시야 밖
  // 그 방향 둘레 3x3 (격자가 depth 픽셀 간격과 비슷해 빈 칸이 생긴다): 가장 가까운 측정 거리, 그리고 이 칸 중심에 가장 가까운 측정점
  const float distance = std::sqrt(qx * qx + qy * qy + qz * qz);
  float measured = std::numeric_limits<float>::infinity(), best2 = std::numeric_limits<float>::infinity(), farthest = 0.0F;
  std::size_t own = 0;
  int count = 0;
  for (int r = std::max(0, row - 1); r <= std::min(f.rows - 1, row + 1); ++r)
    for (int c = std::max(0, col - 1); c <= std::min(f.cols - 1, col + 1); ++c) {
      const std::size_t at = static_cast<std::size_t>(r) * static_cast<std::size_t>(f.cols) + static_cast<std::size_t>(c);
      const float range = f.nearest[at];
      if (!std::isfinite(range)) continue;
      ++count;
      measured = std::min(measured, range);
      farthest = std::max(farthest, range);
      const float dx = f.point[at * 3] - cx, dy = f.point[at * 3 + 1] - cy, dz = f.point[at * 3 + 2] - cz;
      if (dx * dx + dy * dy + dz * dz < best2) best2 = dx * dx + dy * dy + dz * dz, own = at;
    }
  // 그 방향에 측정이 없다 (depth 0 · 그리퍼 마스크 · 시야 밖): 모른다. 3x3 중 5 칸 넘게 비면 구멍 (빈 칸 하나는 격자 틈이라 채운다) —
  //   구멍 가장자리에서 옆 측정이 구멍 안 칸까지 번지지 않게
  if (count < (f.clear_only ? 1 : 5)) return;  // 비우기만 (라이다): 줄 사이 빈 칸도 이웃 줄의 가장 가까운 측정까지는 비었다
  // depth 잡음 σ = depth_noise × 거리² (D435 스테레오: 1 m 5 mm · 2 m 2 cm). 판정 문턱을 이만큼 넓힌다 — 고정 2 cm 였을 때
  //   1 ~ 2 m 의 멀쩡한 바닥이 잡음만으로 "꿰뚫음" 판정을 받아 조금씩 지워졌다
  const float noise = f.depth_noise * measured * measured;
  // 다시 본 화각: 이웃 측정 9 개 모두의 표면보다 확실히 뒤 (occluded_clear 안) 인 칸은 지우고 새로 쌓는다 — 옮긴 물체 속에 갇힌 옛 표면.
  //   9 개 모두를 보는 까닭: 물체 테두리 옆 칸 (뒤 배경) 은 이웃 일부만 앞 표면이라 지우지 않는다
  // 표면 근처인가는 광선 거리로만 재면 안 된다: 비스듬히 본 바닥 · 책상은 표면에서 한 칸 앞뒤도 광선으로는 truncation 을 넘어, 비거나 지워졌다 (메시는 모서리 칸 8 개가 다 있어야 한다)
  const bool close = !f.clear_only && best2 < f.truncation * f.truncation;
  if (f.occluded_clear > 0.0F && !f.clear_only && count == 9 && !close) {
    const float behind = distance - farthest;
    if (behind > f.truncation + 3.0F * noise && behind <= f.occluded_clear) {
      std::memset(v, 0, sizeof(float) * kVoxelFloats);
      return;
    }
  }
  const float gap = measured - distance;  // 이 방향 가장 가까운 측정 표면이 칸보다 이만큼 너머 (+) · 앞 (−)
  if (gap < -f.truncation && !close) return;        // 표면 뒤 (가려졌다): 모른다
  if (f.clear_only && gap <= f.truncation + 3.0F * noise) return;  // 비우기만 하는 장: 표면 근처는 색 있는 장 (카메라) 몫
  float& weight = v[1];
  float observation = f.truncation;  // 확실히 앞 (비었다)
  float euclid = std::numeric_limits<float>::infinity(), trust = 1.0F;
  if (close || gap <= f.truncation + 3.0F * noise) {
    // 표면 근처: 광선 방향 거리가 아니라 가장 가까운 측정점까지의 거리 (비스듬히 본 바닥에서 광선 거리는 몇 배로 커진다). 부호는 광선 앞뒤
    euclid = std::sqrt(best2), trust = f.weight[own];
    observation = std::clamp(distance < f.nearest[own] ? euclid : -euclid, -f.truncation, f.truncation);
  } else if (weight <= 0.0F) {
    return;  // 표면이 있던 적 없는 빈 곳: 비워 둔다
  }
  v[0] = (v[0] * weight + observation * trust) / (weight + trust);
  weight = std::min(weight + trust, f.max_weight);
  // 모습 (자리 · 색): 측정점이 잡음 안 (칸 3/4 · σ 중 큰 것) 이면 그 점으로 평균, 확실히 앞 (칸 1.5 개 · 3σ 중 큰 것 넘게) 이면 빨리 잊는다
  if (euclid < std::max(0.75F * f.voxel_size, noise)) {  // 표면으로 보이는 띠 (칸 3/4) 와 같게 — 면이 칸 경계에 걸려도 한 칸은 잡는다
    const float k = v[8];
    const float* color = &f.color[own * 3];
    const float share = k <= 0.0F ? 1.0F : trust / std::min(weight, kAppearanceWeight + 1.0F), color_share = v[5] < 0.0F ? 1.0F : share;  // 색을 모르던 칸은 처음 온 색이 그대로 된다
    for (int i = 0; i < 3; ++i) {
      v[2 + i] += share * (f.point[own * 3 + static_cast<std::size_t>(i)] - v[2 + i]);
      if (color[0] >= 0.0F) v[5 + i] += color_share * (color[i] - v[5 + i]);
      else if (k <= 0.0F) v[5 + i] = kNoColor;  // 색 없는 점: 이미 본 색은 건드리지 않는다
    }
    v[8] = std::min(k + 1.0F, std::min(f.max_weight, kAppearanceWeight));
  } else if (observation > std::max(1.5F * f.voxel_size, 3.0F * noise)) {
    v[8] *= kSeenThrough;
  }
  if (v[0] >= 0.9F * f.truncation && v[8] < kShowSamples) std::memset(v, 0, sizeof(float) * kVoxelFloats);  // 확실히 비었다
}

class CpuBackend final : public TsdfBackend {
 public:
  explicit CpuBackend(std::vector<float> voxels) : threads_(std::max(1U, std::min(16U, std::thread::hardware_concurrency()))), data_(std::move(voxels)) {}
  [[nodiscard]] std::string name() const override { return "cpu (" + std::to_string(threads_) + " threads)"; }

  void resize(int slots) override { data_.resize(static_cast<std::size_t>(slots) * kBlockVoxels * kVoxelFloats, 0.0F); }

  void reset(const std::vector<int>& slots) override {
    for (const int slot : slots) std::fill_n(voxel(slot, 0), kBlockVoxels * kVoxelFloats, 0.0F);
  }

  void integrate(const TsdfFrame& frame, const std::vector<int>& slots, const std::vector<std::array<int, 3>>& blocks,
                 std::vector<std::uint8_t>& empty) override {
    empty.assign(slots.size(), 0);
    parallel(slots.size(), [&](std::size_t i) {
      const auto& b = blocks[i];
      bool any = false;
      for (int k = 0; k < kBlockVoxels; ++k) {
        float* v = voxel(slots[i], k);
        const float s = frame.voxel_size;
        update_voxel(v, (static_cast<float>(b[0] * kBlock + k % kBlock) + 0.5F) * s, (static_cast<float>(b[1] * kBlock + (k / kBlock) % kBlock) + 0.5F) * s,
                     (static_cast<float>(b[2] * kBlock + k / (kBlock * kBlock)) + 0.5F) * s, frame);
        any = any || v[1] > 0.0F;
      }
      empty[i] = any ? 0 : 1;
    });
  }

  void decay(float factor, int slots) override {
    const std::size_t voxels = std::min(data_.size() / kVoxelFloats, static_cast<std::size_t>(slots) * kBlockVoxels);
    for (std::size_t i = 0; i < voxels; ++i) {
      float* v = &data_[i * kVoxelFloats];
      v[1] *= factor, v[8] *= factor;
      if (v[1] < 0.5F) std::memset(v, 0, sizeof(float) * kVoxelFloats);
    }
  }

  void read(const std::vector<int>& slots, std::vector<float>& out) override {
    constexpr std::size_t per = static_cast<std::size_t>(kBlockVoxels) * kVoxelFloats;
    out.resize(slots.size() * per);
    for (std::size_t i = 0; i < slots.size(); ++i) std::copy_n(voxel(slots[i], 0), per, out.data() + i * per);
  }

  TsdfSurface surface(const std::vector<int>& slots, const std::vector<std::array<int, 3>>& blocks, float min_weight, float voxel_size) override {
    (void)blocks;
    TsdfSurface out;
    const float band = 0.75F * voxel_size;
    for (const int slot : slots)
      for (int k = 0; k < kBlockVoxels; ++k) {
        const float* v = voxel(slot, k);
        if (v[1] < min_weight || v[8] < kShowSamples || std::abs(v[0]) >= band) continue;
        out.positions.push_back({v[2], v[3], v[4]});
        out.colors.push_back(shown_color(v + 5));
      }
    return out;
  }

 private:
  float* voxel(int slot, int k) { return &data_[(static_cast<std::size_t>(slot) * kBlockVoxels + static_cast<std::size_t>(k)) * kVoxelFloats]; }

  template <class Work>
  void parallel(std::size_t count, const Work& work) {
    const std::size_t n = std::min<std::size_t>(threads_, count);
    if (n <= 1) {
      for (std::size_t i = 0; i < count; ++i) work(i);
      return;
    }
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < n; ++t)
      pool.emplace_back([&, t] {
        for (std::size_t i = t; i < count; i += n) work(i);
      });
    for (auto& thread : pool) thread.join();
  }

  unsigned threads_;
  std::vector<float> data_;
};

}  // namespace

std::unique_ptr<TsdfBackend> make_cpu_backend(std::vector<float> voxels) { return std::make_unique<CpuBackend>(std::move(voxels)); }

}  // namespace srf_point_cloud_reconstruction::tsdf
