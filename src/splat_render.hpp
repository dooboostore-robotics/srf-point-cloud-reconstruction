#pragma once

// 스플랫을 그리고 기울기를 구하는 cpu 쪽 계산 (float 는 학습 · 그리기, double 은 유한 차분 시험). 식은 splat_math.inl, 같은 차례의 GPU 판이 splat_opencl.cpp 다: 하나를 고치면 둘 다.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace srf_point_cloud_reconstruction::splat {

constexpr int kTile = 16;           // 화면을 나눈 네모 한 변 (px)
constexpr int kFlat = 10;           // 화면에 놓인 스플랫 (splat_math.inl 의 flat)
constexpr int kPush = 10;           // 화면 쪽 기울기 (push)
constexpr int kChannels = 5;        // 그림의 칸: rgb · 깊이합 Σ z α T · 덮음 Σ α T
constexpr int kFixed = 14;          // 스플랫 값 가운데 색의 나머지 계수 앞까지
constexpr float kCut = 3.0F;        // 이만큼 시그마 밖은 안 그린다
constexpr float kOpaque = 1e-4F;    // 남은 빛이 이보다 적으면 뒤를 안 본다
constexpr int kWindow = 5;          // SSIM 창의 반폭 (11 x 11, 시그마 1.5)
constexpr float kCovered = 0.5F;    // 이만큼 덮은 화소에서만 깊이를 견준다

inline int columns_of(int degree) { return kFixed + 3 * ((degree + 1) * (degree + 1) - 1); }

template <class real>
struct Math {
#define FN static
#define SPLAT_MATH(...) __VA_ARGS__
  static real exp(real x) { return std::exp(x); }
  static real sqrt(real x) { return std::sqrt(x); }
  static real fabs(real x) { return std::fabs(x); }
  static real fmin(real a, real b) { return std::fmin(a, b); }
  static real fmax(real a, real b) { return std::fmax(a, b); }
#include "splat_math.inl"
#undef SPLAT_MATH
#undef FN
};

template <class real>
struct Camera {
  std::array<real, 22> values{};  // splat_math.inl 의 camera
  int width = 0, height = 0;
};

// 배울 사진: rgb (0–1, 화소마다 셋), 깊이 (m, 0 = 모른다. 비면 안 견준다)
template <class real>
struct Target {
  std::vector<real> rgb, depth;
};

struct Weights {
  double ssim = 0.2, depth = 0.0;  // 손실 = (1 − ssim) L1 + ssim (1 − SSIM) + depth · 깊이 L1
};

inline void parallel(std::size_t count, const std::function<void(std::size_t)>& work) {
  const std::size_t threads = std::min<std::size_t>(count, std::clamp(std::thread::hardware_concurrency(), 1U, 16U));
  std::atomic<std::size_t> next{0};
  const auto loop = [&] {
    for (std::size_t i = next++; i < count; i = next++) work(i);
  };
  std::vector<std::thread> pool;
  for (std::size_t t = 1; t < threads; ++t) pool.emplace_back(loop);
  loop();
  for (auto& thread : pool) thread.join();
}

// 스플랫이 걸치는 네모들과 깊이. GPU 도 이것만 돌려준다
struct Bounds {
  std::uint16_t x0 = 1, x1 = 0, y0 = 0, y1 = 0;  // 네모 번호 (양 끝 포함), x0 > x1 = 안 보인다
  float depth = 0.0F;
};

// 네모마다 앞에서부터 늘어놓은 스플랫. entries 의 자리마다 기울기 칸이 하나씩 있어 여럿이 같은 칸에 적지 않는다
struct Tiles {
  int across = 0, down = 0;
  std::vector<std::uint32_t> begin;    // 네모 → entries 의 시작 (네모 수 + 1)
  std::vector<std::uint32_t> entries;  // 스플랫 번호
  std::vector<std::uint32_t> owned;    // 스플랫 → where 의 시작 (스플랫 수 + 1)
  std::vector<std::uint32_t> where;    // 그 스플랫이 있는 entries 의 자리들
  void arrange(const std::vector<Bounds>& bounds, int width, int height);

 private:
  std::vector<std::uint32_t> order_, swap_, cursor_;
};

template <class real>
std::array<std::uint16_t, 2> tile_range(real center, real reach, int size) {  // 비면 {1, 0}
  const real low = std::ceil(center - reach), high = std::floor(center + reach);
  if (!(high >= 0) || !(low <= size - 1) || !(low <= high)) return {1, 0};
  return {static_cast<std::uint16_t>(std::max<real>(low, 0) / kTile), static_cast<std::uint16_t>(std::min<real>(high, static_cast<real>(size - 1)) / kTile)};
}

template <class real>
class Renderer {
 public:
  real cut = kCut;  // 시험은 크게 두어 자르는 턱을 없앤다
  std::vector<real> picture;            // 화소마다 kChannels
  std::vector<real> gradient;           // values 와 같은 꼴
  std::vector<real> screen;             // 스플랫마다 화면 자리의 기울기 u v (px)
  std::array<real, 3> gain_gradient{};  // 로그 배율에 대한 것
  Tiles tiles;

  void draw(const std::vector<real>& values, int full, int degree, const Camera<real>& camera) {
    const int columns = columns_of(full);
    const std::size_t count = values.size() / static_cast<std::size_t>(columns);
    flat_.resize(count * kFlat);
    bounds_.assign(count, {});
    parallel(chunks(count), [&](std::size_t chunk) {
      for (std::size_t i = chunk * kChunk; i < std::min(count, (chunk + 1) * kChunk); ++i) {
        const real* v = &values[i * columns];
        real reach[2];
        if (Math<real>::splat_project(v, camera.values.data(), cut, &flat_[i * kFlat], reach) == 0) continue;
        const auto x = tile_range(flat_[i * kFlat], reach[0], camera.width), y = tile_range(flat_[i * kFlat + 1], reach[1], camera.height);
        if (x[0] > x[1] || y[0] > y[1]) continue;
        bounds_[i] = {x[0], x[1], y[0], y[1], static_cast<float>(flat_[i * kFlat + 5])};
        Math<real>::splat_color(v, camera.values.data(), full, degree, &flat_[i * kFlat + 7]);
      }
    });
    tiles.arrange(bounds_, camera.width, camera.height);
    picture.assign(static_cast<std::size_t>(camera.width) * camera.height * kChannels, 0);
    each_pixel(camera, [&](std::size_t tile, int x, int y, real* pixel) {
      real t = 1, e[2];
      for (std::uint32_t at = tiles.begin[tile]; at < tiles.begin[tile + 1] && t > real(kOpaque); ++at) {
        const real* s = &flat_[tiles.entries[at] * std::size_t{kFlat}];
        const real alpha = Math<real>::splat_alpha(s, real(x), real(y), cut * cut, e), share = alpha * t;
        if (alpha <= 0) continue;
        for (int c = 0; c < 3; ++c) pixel[c] += share * s[7 + c];
        pixel[3] += share * s[5];
        pixel[4] += share;
        t *= 1 - alpha;
      }
    });
  }

  // 그리고 손실을 돌려준다. 기울기는 gradient · screen · gain_gradient 에
  double learn(const std::vector<real>& values, int full, int degree, const Camera<real>& camera, const Target<real>& target, const std::array<real, 3>& gain, const Weights& weights) {
    draw(values, full, degree, camera);
    const double loss = compare(camera, target, gain, weights);
    const int columns = columns_of(full);
    const std::size_t count = values.size() / static_cast<std::size_t>(columns);
    push_.assign(tiles.entries.size() * kPush, 0);
    each_pixel(camera, [&](std::size_t tile, int x, int y, real* pixel) {
      const real* g = &slope_[static_cast<std::size_t>(pixel - picture.data())];
      real t = 1, e[2], left = 0;
      for (int c = 0; c < kChannels; ++c) left += g[c] * pixel[c];
      for (std::uint32_t at = tiles.begin[tile]; at < tiles.begin[tile + 1] && t > real(kOpaque); ++at) {
        const real* s = &flat_[tiles.entries[at] * std::size_t{kFlat}];
        const real alpha = Math<real>::splat_alpha(s, real(x), real(y), cut * cut, e);
        if (alpha <= 0) continue;
        left -= alpha * t * (g[0] * s[7] + g[1] * s[8] + g[2] * s[9] + g[3] * s[5] + g[4]);
        Math<real>::splat_push(s, e, alpha, t, g, left, &push_[at * std::size_t{kPush}]);
        t *= 1 - alpha;
      }
    });
    gradient.assign(values.size(), 0);
    screen.assign(count * 2, 0);
    parallel(chunks(count), [&](std::size_t chunk) {
      for (std::size_t i = chunk * kChunk; i < std::min(count, (chunk + 1) * kChunk); ++i) {
        if (tiles.owned[i] == tiles.owned[i + 1]) continue;
        real push[kPush] = {};
        for (std::uint32_t k = tiles.owned[i]; k < tiles.owned[i + 1]; ++k)
          for (int j = 0; j < kPush; ++j) push[j] += push_[tiles.where[k] * std::size_t{kPush} + j];
        Math<real>::splat_chain(&values[i * columns], camera.values.data(), full, degree, push, &gradient[i * columns]);
        screen[i * 2] = push[0], screen[i * 2 + 1] = push[1];
      }
    });
    return loss;
  }

 private:
  static constexpr std::size_t kChunk = 4096;
  static std::size_t chunks(std::size_t count) { return (count + kChunk - 1) / kChunk; }

  template <class Visit>
  void each_pixel(const Camera<real>& camera, const Visit& visit) {
    parallel(tiles.begin.size() - 1, [&](std::size_t tile) {
      const int left = static_cast<int>(tile) % tiles.across * kTile, top = static_cast<int>(tile) / tiles.across * kTile;
      for (int y = top; y < std::min(top + kTile, camera.height); ++y)
        for (int x = left; x < std::min(left + kTile, camera.width); ++x) visit(tile, x, y, &picture[(static_cast<std::size_t>(y) * camera.width + x) * kChannels]);
    });
  }

  // 가로 · 세로로 나눈 가우스 창 (밖은 0)
  static void blur(std::vector<real>& plane, int width, int height) {
    std::array<real, 2 * kWindow + 1> g{};
    real sum = 0;
    for (int k = -kWindow; k <= kWindow; ++k) sum += g[k + kWindow] = std::exp(real(-k * k) / real(4.5));
    for (real& v : g) v /= sum;
    std::vector<real> across(plane.size());
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        real s = 0;
        for (int k = std::max(-kWindow, -x); k <= std::min(kWindow, width - 1 - x); ++k) s += g[k + kWindow] * plane[static_cast<std::size_t>(y) * width + x + k];
        across[static_cast<std::size_t>(y) * width + x] = s;
      }
    for (int y = 0; y < height; ++y) {
      real* row = &plane[static_cast<std::size_t>(y) * width];
      std::fill(row, row + width, real(0));
      for (int k = std::max(-kWindow, -y); k <= std::min(kWindow, height - 1 - y); ++k) {
        const real* from = &across[static_cast<std::size_t>(y + k) * width];
        for (int x = 0; x < width; ++x) row[x] += g[k + kWindow] * from[x];
      }
    }
  }

  // picture 와 사진의 손실, 화소 칸마다의 기울기 slope_
  double compare(const Camera<real>& camera, const Target<real>& target, const std::array<real, 3>& gain, const Weights& weights) {
    const std::size_t pixels = static_cast<std::size_t>(camera.width) * camera.height;
    slope_.assign(pixels * kChannels, 0);
    std::array<double, 3> losses{};
    parallel(3, [&](std::size_t c) {
      std::array<std::vector<real>, 5> mean;  // x · y · x² · y² · xy
      for (auto& plane : mean) plane.resize(pixels);
      for (std::size_t i = 0; i < pixels; ++i) {
        const real x = gain[c] * picture[i * kChannels + c], y = target.rgb[i * 3 + c];
        mean[0][i] = x, mean[1][i] = y, mean[2][i] = x * x, mean[3][i] = y * y, mean[4][i] = x * y;
      }
      for (auto& plane : mean) blur(plane, camera.width, camera.height);
      const real scale = real(1) / static_cast<real>(pixels * 3);
      double same = 0, off = 0;
      for (std::size_t i = 0; i < pixels; ++i) {
        real d[3];
        same += Math<real>::splat_ssim(mean[0][i], mean[1][i], mean[2][i], mean[3][i], mean[4][i], d);
        mean[0][i] = d[0], mean[2][i] = d[1], mean[4][i] = d[2];
      }
      for (const int k : {0, 2, 4}) blur(mean[k], camera.width, camera.height);  // 창이 대칭이라 되돌리는 것도 같은 창이다
      real pull = 0;
      for (std::size_t i = 0; i < pixels; ++i) {
        const real x = gain[c] * picture[i * kChannels + c], y = target.rgb[i * 3 + c];
        off += std::abs(x - y);
        const real g = scale * (real(1 - weights.ssim) * real((x > y) - (x < y)) - real(weights.ssim) * (mean[0][i] + 2 * x * mean[2][i] + y * mean[4][i]));
        slope_[i * kChannels + c] = g * gain[c];
        pull += g * x;
      }
      gain_gradient[c] = pull;
      losses[c] = ((1 - weights.ssim) * off + weights.ssim * (static_cast<double>(pixels) - same)) / static_cast<double>(pixels * 3);
    });
    double loss = losses[0] + losses[1] + losses[2];
    if (weights.depth <= 0 || target.depth.empty()) return loss;
    for (std::size_t i = 0; i < pixels; ++i) {
      const real z = target.depth[i], sum = picture[i * kChannels + 3], cover = picture[i * kChannels + 4];
      if (z <= 0 || cover < real(kCovered)) continue;
      const real mean = sum / cover, weight = real(weights.depth) / (static_cast<real>(pixels) * std::max<real>(z, 1) * std::max<real>(z, 1)), g = weight * real((mean > z) - (mean < z));
      loss += static_cast<double>(weight * std::abs(mean - z));
      slope_[i * kChannels + 3] = g / cover;
      slope_[i * kChannels + 4] = -g * mean / cover;
    }
    return loss;
  }

  std::vector<real> flat_, push_, slope_;
  std::vector<Bounds> bounds_;
};

}  // namespace srf_point_cloud_reconstruction::splat
