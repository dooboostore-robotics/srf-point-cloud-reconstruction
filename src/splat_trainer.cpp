#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

#include "splat_backend.hpp"
#include "srf_engine/math.hpp"
#include "srf_point_cloud_reconstruction/splat_map.hpp"

namespace srf_point_cloud_reconstruction {
namespace {

using splat::Values;

// 늘리고 줄이는 일정과 문턱 (논문 5.2 절), 학습률: gsplat (Apache-2.0) 의 기본값
constexpr int kRefineEvery = 100, kRefineFrom = 500, kFadeEvery = 3000, kDegreeEvery = 1000;
constexpr float kGrowGradient = 0.0002F;  // 화면 반폭을 1 로 본 자리 기울기의 평균
constexpr float kSmall = 0.01F;           // 장면 크기에 견준 것: 이보다 작으면 복제, 크면 나눈다
constexpr float kHuge = 0.1F;             // 이보다 크면 지운다, 첫 되돌리기 뒤부터: 그 앞에는 나눌 틈도 없이 배운 벽이 지워진다 (0.3 m 안의 사진 21 장에서 늘리는 동안 32 → 20 dB, 끝은 같다). 논문 · gsplat 문서에는 언제부터인지 없다: 재서 정했다
constexpr float kHugeLeast = 0.3F;        // m: 한자리에 서면 장면이 1 m 라 10 cm 가 된다. 0.6 m 안의 사진 38 장에서, 지우며 늘리는 동안 0.1 m 는 27, 0.3 m 는 31 dB (끝은 같다)
constexpr float kFaint = 0.005F;          // 이보다 투명하면 지운다
constexpr float kFaded = 0.01F;           // 되돌릴 때의 불투명도 상한
constexpr int kRecover = 500;             // 되돌린 불투명도를 다시 배우는 걸음 (사진 115 장에서 200 이면 돌아왔다): 그동안 저장과 새 사진에는 되돌리기 전 것을 쓴다
constexpr std::size_t kStepsPerPhoto = 200;  // 사진 한 장이 여는 걸음 (100 장이면 steps 20000 을 다 쓴다): 서 있는 동안 일정을 다 쓰지 않게
constexpr float kSplit = 1.6F;
constexpr float kGainRate = 0.005F;

float logit(float p) { return std::log(p / (1 - p)); }

splat::Camera<float> camera_of(const srf_engine::msgs::CameraInfo& info, const srf_engine::msgs::Transform& map_from_camera, const std::array<double, 6>& row_motion) {
  splat::Camera<float> camera;
  std::transform(row_motion.begin(), row_motion.end(), camera.values.begin() + 16, [](double v) { return static_cast<float>(v); });
  const auto t = srf_engine::math::inverse(map_from_camera);
  const float q[4] = {static_cast<float>(t.rotation.w), static_cast<float>(t.rotation.x), static_cast<float>(t.rotation.y), static_cast<float>(t.rotation.z)};
  splat::Math<float>::splat_rotation(q, camera.values.data());
  camera.values[9] = static_cast<float>(t.translation.x), camera.values[10] = static_cast<float>(t.translation.y), camera.values[11] = static_cast<float>(t.translation.z);
  camera.values[12] = static_cast<float>(info.k[0]), camera.values[13] = static_cast<float>(info.k[4]), camera.values[14] = static_cast<float>(info.k[2]), camera.values[15] = static_cast<float>(info.k[5]);
  camera.width = static_cast<int>(info.width), camera.height = static_cast<int>(info.height);
  if (!std::all_of(camera.values.begin(), camera.values.end(), [](float v) { return std::isfinite(v); })) throw std::invalid_argument("SplatTrainer: 자세나 카메라 값이 유한하지 않다");
  if (camera.width <= 0 || camera.height <= 0 || camera.width > 8192 || camera.height > 8192 || !(info.k[0] > 0) || !(info.k[4] > 0)) throw std::invalid_argument("SplatTrainer: 카메라 값 (크기 · 초점) 이 없다");
  return camera;
}

// 줄 끝의 여분 (step) 을 뺀 바이트들
std::vector<std::uint8_t> packed(const srf_engine::msgs::Image& image, std::size_t pixel_bytes) {
  const std::size_t row = image.width * pixel_bytes, step = image.step == 0 ? row : image.step;
  if (step < row || image.data.size() < step * image.height) throw std::invalid_argument("SplatTrainer: 사진의 바이트가 모자란다");
  std::vector<std::uint8_t> out(row * image.height);
  for (std::size_t y = 0; y < image.height; ++y) std::memcpy(out.data() + y * row, image.data.data() + y * step, row);
  return out;
}

}  // namespace

srf_engine::msgs::Image align_depth(const srf_engine::msgs::Image& depth, const srf_engine::msgs::CameraInfo& from, const srf_engine::msgs::CameraInfo& to, const srf_engine::msgs::Transform& color_from_depth) {
  if (depth.encoding != "16UC1" || !(from.k[0] > 0) || !(from.k[4] > 0) || !(to.k[0] > 0) || !(to.k[4] > 0) || to.width > 8192 || to.height > 8192) throw std::invalid_argument("align_depth: 깊이는 16UC1, 두 카메라 값이 다 있어야 한다");
  const auto bytes = packed(depth, 2);
  srf_engine::msgs::Image out;
  out.header = depth.header, out.width = to.width, out.height = to.height, out.encoding = "16UC1", out.step = to.width * 2;
  std::vector<std::uint16_t> nearest(static_cast<std::size_t>(to.width) * to.height, 0);
  const double wide = to.k[0] / from.k[0] / 2, tall = to.k[4] / from.k[4] / 2;  // 깊이 화소 하나가 색 화면에서 차지하는 반폭
  for (std::uint32_t v = 0; v < depth.height; ++v)
    for (std::uint32_t u = 0; u < depth.width; ++u) {
      std::uint16_t mm = 0;
      std::memcpy(&mm, bytes.data() + (static_cast<std::size_t>(v) * depth.width + u) * 2, 2);
      if (mm == 0) continue;
      const double z = mm * 0.001;
      const auto p = srf_engine::math::apply(color_from_depth, srf_engine::msgs::Vector3{(u - from.k[2]) / from.k[0] * z, (v - from.k[5]) / from.k[4] * z, z});
      if (p.z < 0.05 || p.z > 65.0) continue;
      const double x = to.k[0] * p.x / p.z + to.k[2], y = to.k[4] * p.y / p.z + to.k[5];
      if (!(x > -1e4) || !(x < 1e5) || !(y > -1e4) || !(y < 1e5)) continue;
      const auto here = static_cast<std::uint16_t>(p.z * 1000 + 0.5);
      for (int b = std::max(0, static_cast<int>(std::ceil(y - tall))); b <= std::min<int>(static_cast<int>(to.height) - 1, static_cast<int>(std::floor(y + tall))); ++b)
        for (int a = std::max(0, static_cast<int>(std::ceil(x - wide))); a <= std::min<int>(static_cast<int>(to.width) - 1, static_cast<int>(std::floor(x + wide))); ++a) {
          auto& at = nearest[static_cast<std::size_t>(b) * to.width + static_cast<std::size_t>(a)];
          if (at == 0 || here < at) at = here;
        }
    }
  out.data.resize(nearest.size() * 2);
  std::memcpy(out.data.data(), nearest.data(), out.data.size());
  return out;
}

std::vector<float> splat::harmonics_turn(const float* rotation, int degree) {
  const std::size_t n = static_cast<std::size_t>((degree + 1) * (degree + 1) - 1);
  std::vector<float> out(n * n, 0.0F);
  const float still[22] = {};
  // 기저끼리의 곱을 구 위에서 적분한다. 높이 4 (가우스–르장드르) x 둘레 8 이면 3 차까지 (곱은 6 차) 딱 맞는다
  constexpr float kHeight[2][2] = {{0.33998104F, 0.65214515F}, {0.86113631F, 0.34785485F}};
  for (const auto& [height, weight] : kHeight)
    for (const float z : {height, -height})
      for (int k = 0; k < 8; ++k) {
        const float around = static_cast<float>(k) * 0.78539816F, r = std::sqrt(1 - z * z);
        const float d[3] = {r * std::cos(around), r * std::sin(around), z};
        float turned[3], from[15], to[15];
        for (int i = 0; i < 3; ++i) turned[i] = rotation[3 * i] * d[0] + rotation[3 * i + 1] * d[1] + rotation[3 * i + 2] * d[2];
        Math<float>::splat_basis(d, still, degree, from), Math<float>::splat_basis(turned, still, degree, to);
        for (std::size_t i = 0; i < n; ++i)
          for (std::size_t j = 0; j < n; ++j) out[i * n + j] += weight * 0.78539816F * to[i] * from[j];
      }
  return out;
}

struct SplatTrainer::State {
  struct View {
    splat::Camera<float> camera;
    srf_engine::msgs::Transform given;
    std::array<float, 3> gain{}, first{}, second{};  // 로그 배율과 Adam 의 평균
    int seen = 0;
  };
  SplatOptions options;
  std::unique_ptr<splat::SplatBackend> backend;
  std::string name;
  bool left = false;  // leave_gpu 뒤
  std::vector<View> views;
  std::vector<std::size_t> order;
  std::vector<std::int32_t> owner;  // 스플랫마다 처음 놓은 사진 (−1 = 처음부터 있던 것): 그 사진이 옮겨지면 같이 간다
  std::vector<float> solid;         // 스플랫마다 되돌리기 전의 불투명도 (logit). 다시 배우는 kRecover 걸음 동안만, 아니면 비어 있다
  std::mt19937 random{1};
  int done = 0, faded = 0;
  int opened = 0;  // 마지막 사진을 넣었을 때의 걸음: 학습률과 늘리기는 여기서 limit 까지를 한 일정으로 본다 (사진을 다 넣고 배우면 처음부터 끝까지)
  std::size_t count = 0;
  float extent = 1.0F;  // 장면 크기: 카메라들이 퍼진 반지름

  [[nodiscard]] int degree() const { return std::min(options.sh_degree, done / kDegreeEvery); }

  [[nodiscard]] int limit() const { return static_cast<int>(std::min(static_cast<std::size_t>(options.steps), views.size() * kStepsPerPhoto)); }
  void show_solid(Values& values) const {
    const std::size_t columns = static_cast<std::size_t>(splat::columns_of(values.degree));
    for (std::size_t i = 0; i < solid.size(); ++i) values.values[i * columns + 10] = std::max(values.values[i * columns + 10], solid[i]);
  }

  // 장치에 싣는다. GPU 가 모자라면 (늘리다가 옛 값은 이미 놓았다) 실으려던 것을 cpu 에 두고 던진다
  void load(const Values& values) {
    try {
      backend->load(values);
    } catch (...) {
      leave_gpu(values);
      throw;
    }
  }

  // GPU 를 놓는다: 배운 것 (values) 과 사진의 잰 깊이만 PC 로 — 저장 (splats · filled) 에 드는 것
  void leave_gpu(const Values& values) {
    auto cpu = splat::make_cpu_backend();
    if (values.size() > 0) cpu->load(values);
    for (std::size_t i = 0; i < views.size(); ++i) {
      splat::Photo photo{views[i].camera.width, views[i].camera.height, {}, {}};
      try {
        backend->depth(i, photo.depth);
      } catch (const std::exception&) {
        photo.depth.clear();  // 없으면 채울 때 그린 깊이로 본다
      }
      cpu->add(photo);
    }
    backend = std::move(cpu), name = backend->name(), left = true;
  }

  void measure() {
    std::array<float, 3> middle{};
    std::vector<std::array<float, 3>> at;
    for (const View& view : views) {
      const auto& c = view.camera.values;
      std::array<float, 3> p{};
      for (std::size_t i = 0; i < 3; ++i) p[i] = -(c[i] * c[9] + c[3 + i] * c[10] + c[6 + i] * c[11]), middle[i] += p[i] / static_cast<float>(views.size());
      at.push_back(p);
    }
    float most = 0;
    for (const auto& p : at) most = std::max(most, std::hypot(p[0] - middle[0], p[1] - middle[1], p[2] - middle[2]));
    extent = std::max(1.1F * most, 1.0F);  // 한자리에 서 있어도 방의 크기로 본다
  }

  [[nodiscard]] std::vector<float> rates() const {
    const float part = std::min(1.0F, static_cast<float>(done - opened) / static_cast<float>(std::max(limit() - opened, 1)));
    std::vector<float> out(static_cast<std::size_t>(splat::columns_of(options.sh_degree)), 2.5e-3F / 20);
    const auto put = [&](int from, int many, float rate) { std::fill_n(out.begin() + from, many, rate); };
    put(0, 3, 1.6e-4F * extent * std::pow(0.01F, part)), put(3, 3, 5e-3F), put(6, 4, 1e-3F), put(10, 1, 5e-2F), put(11, 3, 2.5e-3F);
    return out;
  }

  // 흐린 자리에 스플랫을 늘리고 (작으면 복제, 크면 둘로), 투명하거나 너무 큰 것을 지운다
  void refine() {
    Values old, next;
    std::vector<float> moved;
    backend->save(old), backend->moved(moved);
    const std::size_t columns = static_cast<std::size_t>(splat::columns_of(old.degree));
    std::vector<std::size_t> grow;
    std::vector<std::int32_t> owned;
    std::vector<float> opaque;
    std::vector<bool> kept(old.size()), split(old.size());
    std::size_t alive = 0;
    const auto largest = [&](const float* v) { return std::exp(std::max({v[3], v[4], v[5]})); };
    for (std::size_t i = 0; i < old.size(); ++i) {
      const float* v = &old.values[i * columns];
      kept[i] = v[10] > logit(kFaint) && (faded == 0 || largest(v) < std::max(kHuge * extent, kHugeLeast)) && std::all_of(v, v + columns, [](float x) { return std::isfinite(x); });
      alive += kept[i];
      if (kept[i] && moved[i * 2] > kGrowGradient * moved[i * 2 + 1]) grow.push_back(i);
    }
    const std::size_t room = options.max_splats > alive ? options.max_splats - alive : 0;
    if (grow.size() > room) {  // 자리가 모자라면 많이 움직이려는 것부터
      const auto mean = [&](std::size_t i) { return moved[i * 2] / moved[i * 2 + 1]; };
      std::nth_element(grow.begin(), grow.begin() + static_cast<std::ptrdiff_t>(room), grow.end(), [&](std::size_t a, std::size_t b) { return mean(a) > mean(b); });
      grow.resize(room);
    }
    next.degree = old.degree;
    const auto put = [&](const std::vector<float>& value, bool fresh) {
      next.values.insert(next.values.end(), value.begin(), value.end());
      if (fresh) next.first.resize(next.values.size(), 0.0F), next.second.resize(next.values.size(), 0.0F);
    };
    std::normal_distribution<float> normal;
    std::vector<float> value(columns);
    for (const std::size_t i : grow) {
      const float* v = &old.values[i * columns];
      split[i] = largest(v) > kSmall * extent;
      for (int half = 0; half < (split[i] ? 2 : 1); ++half) {
        value.assign(v, v + columns);
        if (split[i]) {
          float r[9], n[3];
          splat::Math<float>::splat_rotation(v + 6, r);
          for (int k = 0; k < 3; ++k) n[k] = normal(random) * std::exp(v[3 + k]), value[3 + static_cast<std::size_t>(k)] = v[3 + k] - std::log(kSplit);
          for (std::size_t k = 0; k < 3; ++k) value[k] += r[3 * k] * n[0] + r[3 * k + 1] * n[1] + r[3 * k + 2] * n[2];
        }
        put(value, true);
        owned.push_back(owner[i]);
        if (!solid.empty()) opaque.push_back(solid[i]);
      }
    }
    for (std::size_t i = 0; i < old.size(); ++i) {
      if (!kept[i] || split[i]) continue;
      owned.push_back(owner[i]);
      if (!solid.empty()) opaque.push_back(solid[i]);
      const auto from = static_cast<std::ptrdiff_t>(i * columns), to = from + static_cast<std::ptrdiff_t>(columns);
      next.values.insert(next.values.end(), old.values.begin() + from, old.values.begin() + to);
      next.first.insert(next.first.end(), old.first.begin() + from, old.first.begin() + to);
      next.second.insert(next.second.end(), old.second.begin() + from, old.second.begin() + to);
    }
    if (next.size() == 0) throw std::runtime_error("SplatTrainer: 스플랫이 모두 지워졌다 (자세 · 카메라 값을 볼 것)");
    count = next.size(), owner = std::move(owned), solid = std::move(opaque);
    load(next);
  }

  // 아직 덮이지 않은 화소의 깊이에서 첫 스플랫을 만든다 (네 화소마다 하나). 이미 있는 곳은 배운 것을 그대로 둔다
  void seed(const splat::Camera<float>& camera, const splat::Photo& photo) {
    constexpr int kStep = 4;
    std::vector<float> picture;
    Values values;
    if (count > 0) backend->save(values);
    if (!solid.empty()) {
      Values shown = values;
      show_solid(shown), load(shown);
    }
    if (count > 0) backend->draw(camera, degree(), picture);
    values.degree = options.sh_degree;
    const std::size_t columns = static_cast<std::size_t>(splat::columns_of(values.degree)), before = values.values.size();
    const auto& c = camera.values;
    for (int y = kStep / 2; y < camera.height; y += kStep)
      for (int x = kStep / 2; x < camera.width; x += kStep) {
        const std::size_t i = static_cast<std::size_t>(y) * camera.width + x;
        if (photo.depth[i] == 0 || values.values.size() / columns >= options.max_splats || (!picture.empty() && picture[i * splat::kChannels + 4] >= splat::kCovered)) continue;
        const float z = static_cast<float>(photo.depth[i]) * 0.001F;
        const float at[3] = {(static_cast<float>(x) - c[14]) / c[12] * z - c[9], (static_cast<float>(y) - c[15]) / c[13] * z - c[10], z - c[11]};
        const std::size_t to = values.values.size();
        values.values.resize(to + columns, 0.0F);
        float* v = &values.values[to];
        for (int k = 0; k < 3; ++k) {
          v[k] = c[k] * at[0] + c[3 + k] * at[1] + c[6 + k] * at[2];
          v[3 + k] = std::log(static_cast<float>(kStep) * z / c[12]);
          v[11 + k] = (static_cast<float>(photo.rgb[i * 3 + static_cast<std::size_t>(k)]) / 255.0F - 0.5F) / 0.28209479177387814F;
        }
        v[6] = 1.0F;
      }
    if (values.values.size() == before && solid.empty()) return;
    values.first.resize(values.values.size(), 0.0F), values.second.resize(values.values.size(), 0.0F);
    count = values.size();
    if (!solid.empty()) solid.resize(count, 0.0F);
    owner.resize(count, static_cast<std::int32_t>(views.size()) - 1);  // 방금 넣은 사진
    load(values);
  }

  void fade() {
    Values values;
    backend->save(values);
    const std::size_t columns = static_cast<std::size_t>(splat::columns_of(values.degree));
    solid.clear(), faded = done;
    for (std::size_t i = 10; i < values.values.size(); i += columns) solid.push_back(values.values[i]), values.values[i] = std::min(values.values[i], logit(kFaded)), values.first[i] = values.second[i] = 0.0F;
    load(values);
  }

  void balance(View& view, const std::array<float, 3>& gradient) {
    ++view.seen;
    for (std::size_t c = 0; c < 3; ++c) {
      view.first[c] = splat::kBeta1 * view.first[c] + (1 - splat::kBeta1) * gradient[c];
      view.second[c] = splat::kBeta2 * view.second[c] + (1 - splat::kBeta2) * gradient[c] * gradient[c];
      const float first = view.first[c] / (1 - std::pow(splat::kBeta1, static_cast<float>(view.seen))), second = view.second[c] / (1 - std::pow(splat::kBeta2, static_cast<float>(view.seen)));
      const float change = kGainRate * first / (std::sqrt(second) + splat::kAdamEpsilon);
      view.gain[c] -= change;
      for (View& other : views) other.gain[c] += change / static_cast<float>(views.size());  // 모두 같이 밝아지는 것은 색이 맡는다
    }
  }
};

SplatTrainer::SplatTrainer(Splats initial, SplatOptions options) : state_(std::make_unique<State>()) {
  State& s = *state_;
  const std::size_t count = initial.size(), have = initial.harmonics_per_splat();
  if (initial.scales.size() != count || initial.rotations.size() != count || initial.opacities.size() != count || initial.harmonics.size() != count * have) throw std::invalid_argument("SplatTrainer: 배열 길이가 안 맞다");
  if (options.sh_degree < 0 || options.sh_degree > 3 || initial.sh_degree < 0 || initial.sh_degree > 3 || options.steps < 1) throw std::invalid_argument("SplatTrainer: sh_degree 는 0–3, steps 는 1 부터");
  s.options = std::move(options);
  s.count = count;
  s.owner.assign(count, -1);
  Values values;
  values.degree = s.options.sh_degree;
  const std::size_t columns = static_cast<std::size_t>(splat::columns_of(values.degree)), rest = columns / 3 - 4, had = have / 3 - 1;
  values.values.assign(count * columns, 0.0F);
  for (std::size_t i = 0; i < count; ++i) {
    float* v = &values.values[i * columns];
    std::copy(initial.positions[i].begin(), initial.positions[i].end(), v);
    std::copy(initial.scales[i].begin(), initial.scales[i].end(), v + 3);
    std::copy(initial.rotations[i].begin(), initial.rotations[i].end(), v + 6);
    v[10] = initial.opacities[i];
    const float* color = &initial.harmonics[i * have];
    std::copy_n(color, 3, v + 11);
    for (std::size_t c = 0; c < 3; ++c) std::copy_n(color + 3 + c * had, std::min(had, rest), v + 14 + c * rest);
  }
  values.first.assign(values.values.size(), 0.0F), values.second.assign(values.values.size(), 0.0F);
  std::string log;
#ifndef SRF_ENGINE_HAS_OPENCL
  log = "OpenCL 없이 빌드했다 · ";
#else
  if (s.options.device != "cpu") s.backend = splat::make_opencl_backend(s.options.device, log);
#endif
  if (s.options.device == "cpu") s.backend = splat::make_cpu_backend();
  if (splat::backend_for_tests) s.backend = splat::backend_for_tests();
  if (s.backend == nullptr) throw std::runtime_error("쓸 수 있는 GPU 가 없다 (" + log + "device " + s.options.device + "). 느려도 cpu 로 배우려면 device 를 cpu 로");  // cpu 는 코어를 다 쓰고도 몇십 배 느리다: 몰래 넘어가지 않는다
  s.name = s.backend->name() + (log.empty() ? "" : " (" + log + ")");
  if (count > 0) s.backend->load(values);
}

SplatTrainer::~SplatTrainer() = default;

std::size_t SplatTrainer::add(const SplatPhoto& photo) {
  if (photo.image.encoding != "rgb8" || photo.image.width != photo.camera.width || photo.image.height != photo.camera.height) throw std::invalid_argument("SplatTrainer::add: 사진은 rgb8 이고 카메라 값과 크기가 같아야 한다");
  State::View view;
  view.camera = camera_of(photo.camera, photo.map_from_camera, photo.row_motion);
  view.given = photo.map_from_camera;
  splat::Photo pixels{view.camera.width, view.camera.height, packed(photo.image, 3), {}};
  if (!photo.depth.data.empty()) {
    if (photo.depth.encoding != "16UC1" || photo.depth.width != photo.image.width || photo.depth.height != photo.image.height) throw std::invalid_argument("SplatTrainer::add: 깊이는 16UC1 이고 사진과 크기가 같아야 한다");
    const auto bytes = packed(photo.depth, 2);
    pixels.depth.resize(bytes.size() / 2);
    std::memcpy(pixels.depth.data(), bytes.data(), bytes.size());
  }
  state_->backend->add(pixels);
  state_->views.push_back(view);
  if (!state_->order.empty()) state_->order.push_back(state_->views.size() - 1);  // 새 사진부터 배운다
  state_->opened = state_->done;
  state_->measure();
  if (!pixels.depth.empty()) try {
      state_->seed(view.camera, pixels);
    } catch (...) {  // 이 사진은 안 들어갔다
      state_->views.pop_back();
      std::replace(state_->owner.begin(), state_->owner.end(), static_cast<std::int32_t>(state_->views.size()), -1);
      std::erase(state_->order, state_->views.size());
      throw;
    }
  return state_->views.size() - 1;
}

std::size_t SplatTrainer::thin() {
  State& s = *state_;
  if (s.views.size() < 2) throw std::logic_error("SplatTrainer::thin: 사진이 둘은 있어야 한다");
  const auto apart = [&](std::size_t a, std::size_t b) {  // 5 cm 와 3° 를 같게 본다
    const auto &p = s.views[a].given, &q = s.views[b].given;
    const double turn = std::abs(p.rotation.w * q.rotation.w + p.rotation.x * q.rotation.x + p.rotation.y * q.rotation.y + p.rotation.z * q.rotation.z);
    return std::hypot(p.translation.x - q.translation.x, p.translation.y - q.translation.y, p.translation.z - q.translation.z) / 0.05 + 2 * std::acos(std::min(turn, 1.0)) / 0.0524;
  };
  std::size_t gone = 0, heir = 1;
  double least = apart(0, 1);
  for (std::size_t a = 0; a < s.views.size(); ++a)
    for (std::size_t b = a + 1; b < s.views.size(); ++b)
      if (const double d = apart(a, b); d < least) least = d, gone = a, heir = b;
  s.backend->remove(gone);
  s.views.erase(s.views.begin() + static_cast<std::ptrdiff_t>(gone));
  std::erase(s.order, gone);
  for (auto& photo : s.order) photo -= photo > gone;
  for (auto& photo : s.owner) {  // 그 사진이 놓은 스플랫은 겹치던 사진을 따라간다
    if (photo == static_cast<std::int32_t>(gone)) photo = static_cast<std::int32_t>(heir);
    photo -= photo > static_cast<std::int32_t>(gone);
  }
  return gone;
}

void SplatTrainer::move(const std::vector<srf_engine::msgs::Transform>& map_from_camera) {
  State& s = *state_;
  if (map_from_camera.size() != s.views.size()) throw std::invalid_argument("SplatTrainer::move: 사진마다 자세 하나씩");
  std::vector<std::array<float, 12>> moves;  // 사진마다 새 map <- 옛 map (행 우선 3 x 3 · 옮김)
  std::vector<std::array<float, 4>> turns;
  std::vector<std::vector<float>> colors;  // 사진마다 색 계수를 돌리는 행렬
  for (std::size_t i = 0; i < s.views.size(); ++i) {
    auto& view = s.views[i];
    const auto change = srf_engine::math::compose(map_from_camera[i], srf_engine::math::inverse(view.given)), back = srf_engine::math::inverse(change);
    const auto& r = change.rotation;
    turns.push_back({static_cast<float>(r.w), static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.z)});
    auto& m = moves.emplace_back();
    splat::Math<float>::splat_rotation(turns.back().data(), m.data());
    colors.push_back(splat::harmonics_turn(m.data(), s.options.sh_degree));
    m[9] = static_cast<float>(change.translation.x), m[10] = static_cast<float>(change.translation.y), m[11] = static_cast<float>(change.translation.z);
    const auto old = view.camera.values;  // 카메라 <- 옛 map 뒤에 옛 map <- 새 map
    const float t[3] = {static_cast<float>(back.translation.x), static_cast<float>(back.translation.y), static_cast<float>(back.translation.z)};
    for (std::size_t row = 0; row < 3; ++row) {
      for (std::size_t c = 0; c < 3; ++c) view.camera.values[row * 3 + c] = old[row * 3] * m[c * 3] + old[row * 3 + 1] * m[c * 3 + 1] + old[row * 3 + 2] * m[c * 3 + 2];
      view.camera.values[9 + row] = old[row * 3] * t[0] + old[row * 3 + 1] * t[1] + old[row * 3 + 2] * t[2] + old[9 + row];
    }
    view.given = map_from_camera[i];
  }
  s.measure();
  if (s.count == 0) return;
  Values values;
  s.backend->save(values);
  const std::size_t columns = static_cast<std::size_t>(splat::columns_of(values.degree));
  for (std::size_t i = 0; i < s.count; ++i) {
    if (s.owner[i] < 0) continue;
    const auto& m = moves[static_cast<std::size_t>(s.owner[i])];
    const auto& r = turns[static_cast<std::size_t>(s.owner[i])];
    float* v = &values.values[i * columns];
    const float p[3] = {v[0], v[1], v[2]}, q[4] = {v[6], v[7], v[8], v[9]};
    for (std::size_t k = 0; k < 3; ++k) v[k] = m[k * 3] * p[0] + m[k * 3 + 1] * p[1] + m[k * 3 + 2] * p[2] + m[9 + k];
    v[6] = r[0] * q[0] - r[1] * q[1] - r[2] * q[2] - r[3] * q[3];
    v[7] = r[0] * q[1] + r[1] * q[0] + r[2] * q[3] - r[3] * q[2];
    v[8] = r[0] * q[2] - r[1] * q[3] + r[2] * q[0] + r[3] * q[1];
    v[9] = r[0] * q[3] + r[1] * q[2] - r[2] * q[1] + r[3] * q[0];
    const auto& turn = colors[static_cast<std::size_t>(s.owner[i])];
    const std::size_t rest = columns / 3 - 4;  // 색마다 1 차부터의 계수
    for (std::size_t c = 0; c < 3; ++c) {
      float* to = v + 14 + c * rest;
      const std::vector<float> from(to, to + rest);
      for (std::size_t k = 0; k < rest; ++k) to[k] = std::inner_product(from.begin(), from.end(), turn.begin() + static_cast<std::ptrdiff_t>(k * rest), 0.0F);
    }
  }
  s.load(values);
}

double SplatTrainer::step() {
  State& s = *state_;
  if (s.left) throw std::runtime_error("SplatTrainer::step: GPU 를 놓았다 (leave_gpu): 사진의 색이 없다");
  if (s.views.empty()) throw std::logic_error("SplatTrainer::step: 사진이 없다");
  if (s.count == 0) throw std::logic_error("SplatTrainer::step: 스플랫이 없다 (첫 스플랫을 주거나 깊이가 있는 사진을 넣을 것)");
  if (s.order.empty()) {
    s.order.resize(s.views.size());
    std::iota(s.order.begin(), s.order.end(), std::size_t{0});
    std::shuffle(s.order.begin(), s.order.end(), s.random);
  }
  const std::size_t photo = s.order.back();
  s.order.pop_back();
  State::View& view = s.views[photo];
  std::array<float, 3> gain{}, pull{};
  for (std::size_t c = 0; c < 3; ++c) gain[c] = std::exp(view.gain[c]);
  const double loss = s.backend->learn(photo, view.camera, s.degree(), gain, {s.options.ssim_weight, s.options.depth_weight}, pull);
  s.balance(view, pull);
  s.backend->adjust(s.rates(), s.done + 1);
  ++s.done;
  if (s.done - s.faded >= kRecover) s.solid.clear();
  const int left = s.limit() - s.done;
  if (s.done - s.opened <= left && s.done % kRefineEvery == 0) {
    if (s.done > kRefineFrom) s.refine();
    if (s.done % kFadeEvery == 0 && left >= 2 * kRecover) s.fade();
  }
  return loss;
}

void SplatTrainer::leave_gpu() {
  State& s = *state_;
  if (s.name == "cpu") return;  // 처음부터 cpu 였거나 이미 놓았다
  Values values;
  if (s.count > 0) s.backend->save(values);
  s.leave_gpu(values);
}

int SplatTrainer::steps_done() const { return state_->done; }
int SplatTrainer::steps_total() const { return state_->limit(); }
std::size_t SplatTrainer::size() const { return state_->count; }
const std::string& SplatTrainer::backend_name() const { return state_->name; }

std::array<double, 3> SplatTrainer::gain(std::size_t photo) const {
  const auto& log = state_->views.at(photo).gain;
  return {std::exp(log[0]), std::exp(log[1]), std::exp(log[2])};
}

Splats SplatTrainer::splats() const {
  Splats out;
  if (state_->count == 0) return out;
  Values values;
  state_->backend->save(values), state_->show_solid(values);
  out.sh_degree = values.degree;
  const std::size_t columns = static_cast<std::size_t>(splat::columns_of(values.degree));
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float* v = &values.values[i * columns];
    out.positions.push_back({v[0], v[1], v[2]});
    out.scales.push_back({v[3], v[4], v[5]});
    out.rotations.push_back({v[6], v[7], v[8], v[9]});
    out.opacities.push_back(v[10]);
    out.harmonics.insert(out.harmonics.end(), v + 11, v + columns);
  }
  return out;
}

Splats SplatTrainer::filled(const TsdfMesh& mesh) const {
  constexpr float kNear = 0.1F, kSolid = 0.9F;  // m · 그린 깊이를 믿는 덮음
  Splats out = splats();
  const Splats more = filling_splats(mesh, out);
  std::vector<bool> blocks(more.size());
  std::vector<float> pixels;
  std::vector<std::uint16_t> measured;
  Values learning;
  if (!state_->solid.empty()) {
    state_->backend->save(learning);
    Values shown = learning;
    state_->show_solid(shown), state_->backend->load(shown);
  }
  for (std::size_t photo = 0; photo < state_->views.size(); ++photo) {
    const auto& camera = state_->views[photo].camera;
    const auto& c = camera.values;
    pixels.assign(static_cast<std::size_t>(camera.width) * camera.height * splat::kChannels, 0.0F);
    state_->backend->draw(camera, state_->degree(), pixels);
    state_->backend->depth(photo, measured);
    for (std::size_t i = 0; i < more.size(); ++i) {
      if (blocks[i]) continue;
      float r[9];
      splat::Math<float>::splat_rotation(more.rotations[i].data(), r);
      const float side = 1.5F * std::exp(more.scales[i][0]);
      for (int k = 0; k < 9 && !blocks[i]; ++k) {  // 원판의 가운데와 둘레. 저마다의 거리로: 비스듬한 바닥은 옆 화소가 훨씬 멀다
        const float a = static_cast<float>(k % 3 - 1) * side, b = static_cast<float>(k / 3 - 1) * side;
        std::array<float, 3> p = more.positions[i];
        for (std::size_t axis = 0; axis < 3; ++axis) p[axis] += r[axis * 3] * a + r[axis * 3 + 1] * b;
        const float z = c[6] * p[0] + c[7] * p[1] + c[8] * p[2] + c[11];
        if (z < kNear) continue;
        const float x = std::round(c[12] * (c[0] * p[0] + c[1] * p[1] + c[2] * p[2] + c[9]) / z + c[14]), y = std::round(c[13] * (c[3] * p[0] + c[4] * p[1] + c[5] * p[2] + c[10]) / z + c[15]);
        if (!(x >= 0 && y >= 0 && x < static_cast<float>(camera.width) && y < static_cast<float>(camera.height))) continue;
        const std::size_t at = static_cast<std::size_t>(y) * camera.width + static_cast<std::size_t>(x);
        const float* pixel = &pixels[at * splat::kChannels];
        const float seen = !measured.empty() && measured[at] != 0 ? static_cast<float>(measured[at]) * 0.001F : pixel[4] > kSolid ? pixel[3] / pixel[4] : 0.0F;
        blocks[i] = z < 0.97F * seen - 0.03F;
      }
    }
  }
  if (!state_->solid.empty()) state_->backend->load(learning);
  const std::size_t harmonics = out.harmonics_per_splat();
  for (std::size_t i = 0; i < more.size(); ++i) {
    if (blocks[i]) continue;
    out.positions.push_back(more.positions[i]), out.scales.push_back(more.scales[i]), out.rotations.push_back(more.rotations[i]), out.opacities.push_back(more.opacities[i]);
    for (std::size_t k = 0; k < harmonics; ++k) out.harmonics.push_back(k < 3 ? more.harmonics[i * 3 + k] : 0.0F);
  }
  return out;
}

SplatPicture SplatTrainer::picture(const srf_engine::msgs::CameraInfo& info, const srf_engine::msgs::Transform& map_from_camera, const std::array<double, 6>& row_motion) const {
  const auto camera = camera_of(info, map_from_camera, row_motion);
  std::vector<float> pixels(static_cast<std::size_t>(camera.width) * camera.height * splat::kChannels, 0.0F);
  if (state_->count > 0) state_->backend->draw(camera, state_->degree(), pixels);
  SplatPicture out{camera.width, camera.height, {}, {}, {}};
  for (std::size_t i = 0; i < pixels.size(); i += splat::kChannels) {
    for (std::size_t c = 0; c < 3; ++c) out.rgb.push_back(static_cast<std::uint8_t>(std::clamp(pixels[i + c], 0.0F, 1.0F) * 255.0F + 0.5F));
    out.depth.push_back(pixels[i + 4] > 0.01F ? pixels[i + 3] / pixels[i + 4] : 0.0F);
    out.cover.push_back(pixels[i + 4]);
  }
  return out;
}

}  // namespace srf_point_cloud_reconstruction
