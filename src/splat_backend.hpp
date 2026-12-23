#pragma once

// SplatTrainer 의 계산 장치 (cpu · OpenCL GPU). splat_trainer.cpp 만 쓴다. 식은 한 벌 (splat_math.inl), 훑는 차례는 splat_render.hpp 와 splat_opencl.cpp 가 같다
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "splat_render.hpp"

namespace srf_point_cloud_reconstruction::splat {

// 스플랫 값 (스플랫마다 columns_of(degree) 개) 과 Adam 의 두 평균. 셋이 같은 꼴
struct Values {
  int degree = 0;
  std::vector<float> values, first, second;
  [[nodiscard]] std::size_t size() const { return values.size() / static_cast<std::size_t>(columns_of(degree)); }
};

struct Photo {  // 장치에 두는 사진: 화소마다 rgb 3 바이트 · 깊이 mm (비면 없다)
  int width = 0, height = 0;
  std::vector<std::uint8_t> rgb;
  std::vector<std::uint16_t> depth;
};

class SplatBackend {
 public:
  virtual ~SplatBackend() = default;
  [[nodiscard]] virtual std::string name() const = 0;
  virtual void add(const Photo& photo) = 0;  // 번호는 넣은 차례
  virtual void remove(std::size_t photo) = 0;  // 뒤의 번호가 하나씩 당겨진다
  virtual void depth(std::size_t photo, std::vector<std::uint16_t>& mm) const = 0;  // 그 사진의 잰 깊이. 없으면 비운다
  virtual void load(const Values& values) = 0;  // 화면 기울기 모음 (moved) 은 0 이 된다
  virtual void save(Values& values) const = 0;
  // 스플랫마다 둘: 화면 자리 기울기 (화면 반폭을 1 로 본 것) 크기의 합 · 보인 횟수. load 뒤부터
  virtual void moved(std::vector<float>& sums) const = 0;
  virtual void draw(const Camera<float>& camera, int degree, std::vector<float>& picture) = 0;  // 화소마다 kChannels
  // 그 사진에 대한 손실. 기울기는 장치에 남고 (adjust 가 쓴다) gain_gradient 만 돌려준다
  virtual double learn(std::size_t photo, const Camera<float>& camera, int degree, const std::array<float, 3>& gain, const Weights& weights, std::array<float, 3>& gain_gradient) = 0;
  virtual void gradient(std::vector<float>& out) const = 0;
  // Adam 한 걸음: rates = 값의 열마다의 학습률, count = 몇 번째 걸음인가 (1 부터)
  virtual void adjust(const std::vector<float>& rates, int count) = 0;
};

// 물건이 rotation (3 x 3, 행 우선) 만큼 돌 때 1 차부터의 색 계수를 돌리는 행렬 (n x n, n = (degree + 1)² − 1): 새 계수 = 행렬 · 옛 계수
std::vector<float> harmonics_turn(const float* rotation, int degree);

constexpr float kBeta1 = 0.9F, kBeta2 = 0.999F, kAdamEpsilon = 1e-15F;

std::unique_ptr<SplatBackend> make_cpu_backend();
inline std::function<std::unique_ptr<SplatBackend>()> backend_for_tests;  // 시험이 실패하는 장치를 끼우는 자리 (tsdf_backend.hpp 와 같다)
#ifdef SRF_ENGINE_HAS_OPENCL
// want: auto | cuda | gpu | mps. 하나도 안 되면 nullptr, 까닭은 log 에 (tsdf_backend.hpp 와 같다)
std::unique_ptr<SplatBackend> make_opencl_backend(const std::string& want, std::string& log);
#endif

}  // namespace srf_point_cloud_reconstruction::splat
