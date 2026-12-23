#pragma once

// TsdfMap 의 칸 계산 장치 (cpu · OpenCL GPU) — tsdf_map.cpp 만 쓴다.
//   칸 값은 블록 (8x8x8) 마다 슬롯 하나, 슬롯 안 칸마다 float 9 개: sdf · weight · 표면 자리 xyz · 색 rgb · 모습 가중치.
//   장마다 CPU 가 방향별 측정 격자 (TsdfFrame) 와 시야 안 블록 목록을 만들고, 장치가 그 블록의 칸마다 같은 식을 돈다
//   (tsdf_cpu.cpp 의 update_voxel 과 tsdf_opencl.cpp 의 커널이 같은 식이다 — 하나를 고치면 둘 다).
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace srf_point_cloud_reconstruction::tsdf {

constexpr int kBlock = 8;                                // 블록 한 변의 칸 수
constexpr int kBlockVoxels = kBlock * kBlock * kBlock;   // 512
constexpr int kVoxelFloats = 9;                          // sdf, weight, px, py, pz, r, g, b, samples
constexpr float kSeenThrough = 0.6F;                     // 꿰뚫어 봤을 때 모습 가중치에 곱한다 (가득 찬 5 → 3 → 1.8: 2 장에 숨는다).
                                                         //   0.35 는 5 → 1.75 로 한 장에 숨어, 실기 회전 중 자세가 잠깐 틀어진 한 장에 이미 본 벽 · 바닥이 사라졌다 (2026-12-16)
constexpr float kShowSamples = 2.0F;                     // 표면으로 보이려면 이만큼 모습 가중치
constexpr float kAppearanceWeight = 5.0F;                // 모습 (자리 · 색) 가중치 상한 — 거리 (max_weight) 보다 작게: 치운 물체의 색이 몇 장 안에 바뀐다

constexpr float kNoColor = -1.0F;                        // 칸 · 측정의 r 이 음수면 색을 모른다 — 모양만 쌓고, 색이 처음 오면 평균 없이 그 색이 된다
// 칸의 색 (rgb 셋) 을 내보낼 값으로. 모르는 색은 회색
inline std::array<std::uint8_t, 3> shown_color(const float* rgb) {
  const auto byte = [](float v) { return static_cast<std::uint8_t>(std::clamp(v, 0.0F, 255.0F)); };
  return rgb[0] < 0.0F ? std::array<std::uint8_t, 3>{160, 160, 160} : std::array<std::uint8_t, 3>{byte(rgb[0]), byte(rgb[1]), byte(rgb[2])};
}

// 한 장: 카메라 광학 프레임의 기울기 (x/z, y/z) 격자마다 가장 가까운 측정
struct TsdfFrame {
  float camera_from_map[12] = {};  // 3x4 행 우선 (회전 | 이동)
  float u0 = 0.0F, v0 = 0.0F, step = 0.004F;
  int cols = 0, rows = 0;
  std::vector<float> nearest;  // cols*rows, 측정 거리 (없으면 +inf)
  std::vector<float> point;    // cols*rows*3, 그 측정점 (map 좌표)
  std::vector<float> color;    // cols*rows*3, 그 색 (0 ~ 255, 모르면 kNoColor)
  std::vector<float> weight;   // cols*rows, 그 측정의 가중치 (0 ~ 1)
  float voxel_size = 0.01F, truncation = 0.04F, max_weight = 20.0F;
  float depth_noise = 0.005F;  // 1 m 에서 depth 잡음 σ (m) — 거리² 로 커진다
  bool clear_only = false;
  float occluded_clear = 0.0F;  // > 0: 이번 장 표면 (3x3 이웃 모두) 보다 이만큼 안쪽 뒤의 칸은 지운다 (옮긴 물체 속에 갇힌 옛 표면). 0 = 안 한다     // 비우기만: 측정 앞의 확실히 빈 칸만 고치고, 표면 근처 칸은 건드리지 않는다 (색 없는 센서 — 3D 라이다)
};

class TsdfBackend {
 public:
  virtual ~TsdfBackend() = default;
  [[nodiscard]] virtual std::string name() const = 0;  // "cpu (8 threads)" · "cuda: …" · "gpu: …" · "mps: …"
  virtual void resize(int slots) = 0;                    // 슬롯 수를 늘린다 (있던 값은 그대로)
  virtual void reset(const std::vector<int>& slots) = 0;  // 새 블록: 0 으로
  // 블록들의 칸을 이 장으로 갱신. empty[i] = 갱신 뒤 blocks[i] 에 남은 칸이 없다 (지도에서 뺀다)
  virtual void integrate(const TsdfFrame& frame, const std::vector<int>& slots, const std::vector<std::array<int, 3>>& blocks,
                         std::vector<std::uint8_t>& empty) = 0;
  virtual void decay(float factor, int slots) = 0;  // 모든 슬롯의 가중치 · 모습 가중치에 곱한다
  // 슬롯들의 칸 값 그대로 (슬롯마다 kBlockVoxels × kVoxelFloats, 순서대로) — 메시를 CPU 에서 만든다
  virtual void read(const std::vector<int>& slots, std::vector<float>& out) = 0;
  [[nodiscard]] virtual TsdfSurface surface(const std::vector<int>& slots, const std::vector<std::array<int, 3>>& blocks, float min_weight,
                                            float voxel_size) = 0;
};

std::unique_ptr<TsdfBackend> make_cpu_backend(std::vector<float> voxels = {});  // voxels: 슬롯 0 부터의 칸 값 (read 가 준 것) — 다른 장치에서 옮겨 올 때

inline std::function<std::unique_ptr<TsdfBackend>()> backend_for_tests;  // 시험이 실패하는 장치를 끼우는 자리. 비어 있으면 (늘) 진짜 장치

#ifdef SRF_ENGINE_HAS_OPENCL
// want: auto | cuda | gpu | mps. 고른 것부터 cuda → gpu → mps 순서로 되는 장치를 쓴다 (NVIDIA = cuda, Apple = mps, 다른 GPU = gpu).
// 하나도 안 되면 nullptr (부른 쪽이 cpu 로). log 에 무엇을 시도했고 왜 넘어갔는지
std::unique_ptr<TsdfBackend> make_opencl_backend(const std::string& want, std::string& log);
#endif

}  // namespace srf_point_cloud_reconstruction::tsdf
