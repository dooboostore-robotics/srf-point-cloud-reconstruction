#include "srf_point_cloud_reconstruction/free_space.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>

#include "tsdf_backend.hpp"

namespace srf_point_cloud_reconstruction {
namespace {
std::uint64_t key_of(std::int64_t x, std::int64_t y, std::int64_t z) {
  constexpr std::int64_t kBias = 1 << 20, kMask = (1 << 21) - 1;
  return (static_cast<std::uint64_t>((x + kBias) & kMask) << 42) | (static_cast<std::uint64_t>((y + kBias) & kMask) << 21) | static_cast<std::uint64_t>((z + kBias) & kMask);
}

// 한 번도 못 본 기둥 · 비스듬히 스쳐 본 아래: 시야의 옆면이 그대로 벽 · 뾰족한 막으로 서고, 위에서 보면 뚫려 있다. 방의 바깥 둘레 안에서는
//   둘레에서 잰 바닥 · 책상 높이를 라플라스로 이은 막을 뚜껑으로 하고, 그 위의 모름은 비운다. 비었다고 본 칸 · 잰 칸은 건드리지 않는다
//   돌려주는 것: 방 안쪽 기둥이면 1 (벽 자리로 남긴 둘레와 그 바깥은 0)
std::vector<std::uint8_t> close_columns(std::vector<std::uint8_t>& label, std::size_t nx, std::size_t ny, std::size_t nz, double voxel) {
  const std::size_t n = nx * ny;
  enum : std::uint8_t { kUnknown, kSoft, kFixed, kSolid };  // 아무것도 못 봤다 · 빈 곳의 밑을 못 쟀다 (막은 그보다 높을 수 없다) · 밑을 쟀다 · 잰 것뿐 (벽 · 기둥: 막이 타고 오르지 않게 이웃에서 뺀다)
  std::vector<std::uint8_t> kind(n, kUnknown);
  std::vector<float> height(n, 0.0F), limit(n, static_cast<float>(nz));
  std::vector<std::size_t> top(n, 0);  // 맨 위 빈 구간의 끝 (그 위 칸), 0 = 빈 칸이 없다
  std::vector<std::uint8_t> ceiling(n, 0);
  {  // 위에서 아래로 한 층씩 (기둥마다 오르내리면 층마다 먼 메모리를 건너뛴다): 맨 위 빈 구간의 끝과 밑, 빈 칸이 없으면 잰 것의 꼭대기
    std::vector<std::uint8_t> state(n, 0);  // 0 빈 칸을 찾는 중 · 1 그 구간 안 · 2 끝
    std::vector<std::size_t> highest(n, 0);
    for (std::size_t z = nz; z-- > 0;)
      for (std::size_t at = 0; at < n; ++at) {
        const std::uint8_t cell = label[at + z * n];
        if (state[at] == 0) {
          if (cell & 1) state[at] = 1, top[at] = z + 1, ceiling[at] = z + 1 < nz && (label[at + (z + 1) * n] & 2);
          else if (highest[at] == 0 && (cell & 2)) highest[at] = z + 1;
        } else if (state[at] == 1 && !(cell & 1)) {
          state[at] = 2, height[at] = static_cast<float>(z + 1), kind[at] = cell & 2 ? kFixed : kSoft;
          if (kind[at] == kSoft) limit[at] = height[at];
        }
      }
    for (std::size_t at = 0; at < n; ++at)
      if (state[at] == 0 && highest[at] > 0) kind[at] = kSolid, height[at] = static_cast<float>(highest[at]);
  }
  // 방의 바깥 둘레: 본 기둥들을 0.5 m 로 닫고 (벽의 못 본 틈), 그 안에 갇힌 것까지. 둘레 0.15 m 는 벽으로 남긴다
  const auto spread = [&](std::vector<std::uint8_t> mask, std::uint8_t value, std::size_t reach) {  // value 인 곳을 reach 칸 넓힌다 (네모꼴)
    for (const bool along_x : {true, false}) {
      const std::size_t lines = along_x ? ny : nx, length = along_x ? nx : ny, step = along_x ? 1 : nx, jump = along_x ? nx : 1;
      for (std::size_t line = 0; line < lines; ++line)
        for (const bool forward : {true, false}) {
          std::size_t since = reach + 1;
          for (std::size_t i = 0; i < length; ++i) {
            auto& m = mask[line * jump + (forward ? i : length - 1 - i) * step];
            const bool set = (m & 1) == value && !(m & 2);  // 2 비트: 이번에 넓힌 것
            since = set ? 0 : since + 1;
            if (!set && since <= reach) m = static_cast<std::uint8_t>(value | 2);
          }
        }
      for (auto& m : mask) m &= 1;
    }
    return mask;
  };
  const std::size_t gap = static_cast<std::size_t>(std::ceil(0.5 / voxel)), wall = static_cast<std::size_t>(std::ceil(0.15 / voxel));
  std::vector<std::uint8_t> inside(n);
  for (std::size_t at = 0; at < n; ++at) inside[at] = kind[at] != kUnknown;
  inside = spread(spread(inside, 1, gap), 0, gap);
  for (std::size_t at = 0; at < n; ++at) inside[at] |= kind[at] != kUnknown;
  std::vector<std::size_t> queue;
  std::vector<std::uint8_t> outside(n, 0);
  const auto visit = [&](std::size_t at) { if (!inside[at] && !outside[at]) outside[at] = 1, queue.push_back(at); };
  for (std::size_t x = 0; x < nx; ++x) visit(x), visit(x + (ny - 1) * nx);
  for (std::size_t y = 0; y < ny; ++y) visit(y * nx), visit(nx - 1 + y * nx);
  for (std::size_t i = 0; i < queue.size(); ++i) {
    const std::size_t at = queue[i], x = at % nx, y = at / nx;
    if (x > 0) visit(at - 1);
    if (x + 1 < nx) visit(at + 1);
    if (y > 0) visit(at - nx);
    if (y + 1 < ny) visit(at + nx);
  }
  for (std::size_t at = 0; at < n; ++at) inside[at] = !outside[at];
  for (std::size_t x = 0; x < nx; ++x) inside[x] = inside[x + (ny - 1) * nx] = 0;  // 상자의 끝은 늘 바깥이다
  for (std::size_t y = 0; y < ny; ++y) inside[y * nx] = inside[nx - 1 + y * nx] = 0;
  const auto core = spread(inside, 0, wall);
  // 막: 가까운 잰 높이로 시작해 라플라스 식을 푼다. 못 잰 밑보다 높아지지 않는다 (비었다고 본 칸은 비어 있다)
  std::vector<std::uint8_t> reached(n, 0);
  const auto flow = [&] {
    for (std::size_t i = 0; i < queue.size(); ++i) {
      const std::size_t at = queue[i], x = at % nx, y = at / nx;
      const auto to = [&](std::size_t next) {
        if (inside[next] && !reached[next] && kind[next] != kSolid) reached[next] = 1, height[next] = std::min(height[at], limit[next]), queue.push_back(next);
      };
      if (x > 0) to(at - 1);
      if (x + 1 < nx) to(at + 1);
      if (y > 0) to(at - nx);
      if (y + 1 < ny) to(at + nx);
    }
  };
  queue.clear();
  for (std::size_t at = 0; at < n; ++at)
    if (kind[at] == kFixed) reached[at] = 1, queue.push_back(at);
  flow();
  queue.clear();
  for (std::size_t at = 0; at < n; ++at)
    if (kind[at] == kSolid) queue.push_back(at);  // 기둥 · 장에 둘러싸인 속: 그 윗면 높이
  flow();
  std::vector<std::size_t> open;
  for (std::size_t at = 0; at < n; ++at)
    if (inside[at] && reached[at] && (kind[at] == kUnknown || kind[at] == kSoft)) open.push_back(at);
  for (int round = 0; round < 200; ++round)
    for (const std::size_t at : open) {
      const std::size_t x = at % nx, y = at / nx;
      float sum = 0.0F;
      int count = 0;
      const auto add = [&](std::size_t next) { if (reached[next]) sum += height[next], ++count; };
      if (x > 0) add(at - 1);
      if (x + 1 < nx) add(at + 1);
      if (y > 0) add(at - nx);
      if (y + 1 < ny) add(at + nx);
      if (count > 0) height[at] = std::min(limit[at], height[at] + 1.8F * (sum / static_cast<float>(count) - height[at]));
    }
  // 뚜껑: 천장을 쟀으면 그 아래까지, 못 봤으면 빈 곳의 꼭대기 (95 %) 에서 평평하게
  std::vector<std::size_t> tops;
  for (const auto t : top) if (t > 0) tops.push_back(t);
  if (tops.empty()) return core;
  const auto high = tops.begin() + static_cast<std::ptrdiff_t>(tops.size() * 95 / 100);
  std::nth_element(tops.begin(), high, tops.end());
  const std::size_t lid = std::min(*high, nz - 1);
  for (std::size_t at = 0; at < n; ++at) {
    if (!core[at] || (kind[at] != kSolid && !reached[at]) || at % nx == 0 || at % nx + 1 == nx || at < nx || at + nx >= n) continue;  // 상자의 둘레 한 칸은 늘 모름이다
    const std::size_t from = std::max<std::size_t>(1, static_cast<std::size_t>(std::max(0.0F, std::round(height[at])))), to = ceiling[at] && top[at] >= lid ? top[at] : lid;  // 그보다 낮은 데서 잰 것 (선반 · 떠 있는 조각) 은 천장이 아니다
    for (std::size_t z = from; z < to; ++z)
      if (auto& cell = label[at + z * n]; cell == 0) cell = 1;
  }
  return core;
}

}  // namespace

void FreeSpace::carve(const tsdf::TsdfFrame& f, const srf_engine::msgs::Vector3& camera, double range, double surface_range) {
  const double size = cell_ * kBlock, radius = size * std::sqrt(3.0) / 2.0;
  const auto low = [&](double v) { return static_cast<int>(std::floor((v - range) / size)); };
  const auto high = [&](double v) { return static_cast<int>(std::floor((v + range) / size)); };
  const float* m = f.camera_from_map;
  const auto project = [&](double x, double y, double z) { return std::array<double, 3>{m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], m[8] * x + m[9] * y + m[10] * z + m[11]}; };
  for (int bz = low(camera.z); bz <= high(camera.z); ++bz)
    for (int by = low(camera.y); by <= high(camera.y); ++by)
      for (int bx = low(camera.x); bx <= high(camera.x); ++bx) {
        const auto q = project((bx + 0.5) * size, (by + 0.5) * size, (bz + 0.5) * size);
        if (q[2] < -radius || std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) > range + radius) continue;
        if (q[2] > radius) {  // 시야 밖 블록
          const double slack = radius / (q[2] - radius), u = q[0] / q[2], v = q[1] / q[2];
          if (u < f.u0 - slack || u > f.u0 + f.cols * f.step + slack || v < f.v0 - slack || v > f.v0 + f.rows * f.step + slack) continue;
        }
        Block* block = nullptr;
        for (int k = 0; k < kBlock * kBlock * kBlock; ++k) {
          const auto p = project((bx * kBlock + (k & 7) + 0.5) * cell_, (by * kBlock + ((k >> 3) & 7) + 0.5) * cell_, (bz * kBlock + (k >> 6) + 0.5) * cell_);
          if (p[2] <= 0.05) continue;
          const int col = static_cast<int>(std::floor((p[0] / p[2] - f.u0) / f.step)), row = static_cast<int>(std::floor((p[1] / p[2] - f.v0) / f.step));
          if (col < 1 || row < 1 || col + 1 >= f.cols || row + 1 >= f.rows) continue;
          const double distance = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
          if (distance > range) continue;
          float nearest = std::numeric_limits<float>::infinity();
          int seen = 0;
          for (int r = row - 1; r <= row + 1; ++r)
            for (int c = col - 1; c <= col + 1; ++c)
              if (const float d = f.nearest[static_cast<std::size_t>(r) * static_cast<std::size_t>(f.cols) + static_cast<std::size_t>(c)]; std::isfinite(d)) ++seen, nearest = std::min(nearest, d);
          const double margin = nearest <= surface_range ? 0.75 * f.truncation : f.truncation + 3.0 * f.depth_noise * nearest * nearest;
          if (seen < 5 || distance > nearest - margin) continue;  // 측정이 드문 방향은 모른다 (TSDF 와 같은 문턱)
          if (block == nullptr) block = &blocks_[key_of(bx, by, bz)];
          if (auto& n = (*block)[static_cast<std::size_t>(k)]; n < 255) ++n;
        }
      }
}

bool FreeSpace::free(int x, int y, int z) const {
  const auto found = blocks_.find(key_of(x >> 3, y >> 3, z >> 3));
  return found != blocks_.end() && found->second[static_cast<std::size_t>((x & 7) + (y & 7) * kBlock + (z & 7) * kBlock * kBlock)] >= 2;
}

void FreeSpace::clear_outside_radius(const srf_engine::msgs::Vector3& center, double radius) {
  const double size = kBlock * cell_;
  std::erase_if(blocks_, [&](const auto& entry) {
    const auto middle = [&](int shift) { return (static_cast<double>((entry.first >> shift) & ((1U << 21) - 1)) - (1 << 20) + 0.5) * size; };
    return std::hypot(middle(42) - center.x, middle(21) - center.y, middle(0) - center.z) > radius;
  });
}

void FreeSpace::extend(std::array<double, 3>& low, std::array<double, 3>& high) const {
  for (const auto& [key, block] : blocks_)
    for (std::size_t k = 0; k < 3; ++k) {
      const double at = (static_cast<double>((key >> (42 - 21 * k)) & ((1U << 21) - 1)) - (1 << 20)) * kBlock * cell_;
      low[k] = std::min(low[k], at), high[k] = std::max(high[k], at + kBlock * cell_);
    }
}

TsdfMesh closed_mesh(const TsdfVoxels& voxels, const FreeSpace& space, int smooth, double lambda, double mu) {
  constexpr int kB = TsdfVoxels::kBlock;
  constexpr std::size_t kMaxCells = 400'000'000;
  TsdfMesh out;
  if (voxels.blocks.empty()) return out;
  std::array<int, 3> low{std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), std::numeric_limits<int>::max()}, high{std::numeric_limits<int>::min(), std::numeric_limits<int>::min(), std::numeric_limits<int>::min()};
  for (const auto& b : voxels.blocks)
    for (std::size_t k = 0; k < 3; ++k) low[k] = std::min(low[k], b[k] * kB - 1), high[k] = std::max(high[k], b[k] * kB + kB);  // 둘레 한 칸은 늘 모름: 거기서 닫힌다
  {  // 비었다고 본 곳도 담는다 (카메라 앞을 상자 면으로 막지 않게)
    std::array<double, 3> from, to;
    for (std::size_t k = 0; k < 3; ++k) from[k] = low[k] * double{voxels.voxel_size}, to[k] = high[k] * double{voxels.voxel_size};
    space.extend(from, to);
    for (std::size_t k = 0; k < 3; ++k) low[k] = std::min(low[k], static_cast<int>(std::floor(from[k] / voxels.voxel_size)) - 1), high[k] = std::max(high[k], static_cast<int>(std::ceil(to[k] / voxels.voxel_size)) + 1);
  }
  const std::size_t nx = static_cast<std::size_t>(high[0] - low[0] + 1), ny = static_cast<std::size_t>(high[1] - low[1] + 1), nz = static_cast<std::size_t>(high[2] - low[2] + 1);
  if (nx * ny * nz > kMaxCells) return out;
  // 칸마다: 1 비트 = 비었다 (표면 앞), 2 비트 = TSDF 가 쟀다
  std::vector<std::uint8_t> label(nx * ny * nz, 0);
  const std::size_t step_y = nx, step_z = nx * ny;
  const double ratio = voxels.voxel_size / space.cell();
  std::vector<std::thread> pool;
  const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency() / 2, 1, 8);
  for (std::size_t part = 0; part < threads; ++part) pool.emplace_back([&, part] {
  for (std::size_t z = 1 + part; z + 1 < nz; z += threads)
    for (std::size_t y = 1; y + 1 < ny; ++y) {
      const int cy = static_cast<int>(std::floor((low[1] + static_cast<int>(y) + 0.5) * ratio)), cz = static_cast<int>(std::floor((low[2] + static_cast<int>(z) + 0.5) * ratio));
      int last = std::numeric_limits<int>::min();
      bool empty = false;
      for (std::size_t x = 1; x + 1 < nx; ++x) {
        if (const int cx = static_cast<int>(std::floor((low[0] + static_cast<int>(x) + 0.5) * ratio)); cx != last) last = cx, empty = space.free(cx, cy, cz);
        label[x + y * step_y + z * step_z] = empty ? 1 : 0;
      }
    }
  });
  for (auto& t : pool) t.join();
  std::vector<std::size_t> starts;  // 블록 → label 의 첫 칸
  for (std::size_t b = 0; b < voxels.blocks.size(); ++b) {
    const std::size_t start = static_cast<std::size_t>(voxels.blocks[b][0] * kB - low[0]) + static_cast<std::size_t>(voxels.blocks[b][1] * kB - low[1]) * step_y + static_cast<std::size_t>(voxels.blocks[b][2] * kB - low[2]) * step_z;
    for (std::size_t k = 0; k < static_cast<std::size_t>(TsdfVoxels::kBlockVoxels); ++k)
      if (const float* v = &voxels.data[(b * TsdfVoxels::kBlockVoxels + k) * TsdfVoxels::kFloats]; v[1] > 0.0F) {
        auto& cell = label[start + k % kB + (k / kB) % kB * step_y + k / (kB * kB) * step_z];
        if (v[1] >= voxels.min_weight) cell = v[0] < 0.0F ? 2 : 3;
        else if (cell == 0 && v[0] >= 0.0F) cell = 1;  // 한 번만 잰 칸: 빈 쪽이라는 것만 쓴다
      }
  }
  // 기둥 (둘레 한 칸까지) 에서 잰 것의 꼭대기: 그보다 위를 막는 면 — 못 본 천장 자리의 뚜껑, 벽 위 · 방 바깥의 껍데기 — 은 내지 않는다. 방 안이 보이는 것이 먼저다
  std::vector<std::uint32_t> measured_top(step_z, 0);
  for (std::size_t z = nz; z-- > 0;)
    for (std::size_t c = 0; c < step_z; ++c)
      if (measured_top[c] == 0 && (label[c + z * step_z] & 2)) measured_top[c] = static_cast<std::uint32_t>(z + 1);
  {
    const auto own = measured_top;
    for (std::size_t y = 1; y + 1 < ny; ++y)
      for (std::size_t x = 1; x + 1 < nx; ++x)
        for (const std::size_t row : {y - 1, y, y + 1})
          for (const std::size_t col : {x - 1, x, x + 1}) measured_top[x + y * nx] = std::max(measured_top[x + y * nx], own[col + row * nx]);
  }
  const auto inside = close_columns(label, nx, ny, nz, voxels.voxel_size);
  // 이어진 덩어리: (1) 본 표면이 하나도 없이 빈 곳에 떠 있는 모름은 지어낸 덩어리다 → 비운다, (2) 모름 속에 갇힌 작은 빈 주머니 (10 리터 아래) 는 어디서도 안 보인다 → 막는다
  {
    const std::size_t small = static_cast<std::size_t>(0.01 / std::pow(static_cast<double>(voxels.voxel_size), 3.0));
    const std::array<std::ptrdiff_t, 6> around{1, -1, static_cast<std::ptrdiff_t>(step_y), -static_cast<std::ptrdiff_t>(step_y), static_cast<std::ptrdiff_t>(step_z), -static_cast<std::ptrdiff_t>(step_z)};
    std::vector<std::size_t> group;
    constexpr std::uint8_t kDone = 4, kBase = 8;
    // 거의 다인 것부터 훑지 않고 가른다: 상자의 바닥 · 천장에서 이어진 모름은 바깥이고, 0.5 m 넘게 이어진 빈 기둥은 주머니가 아니다. 남은 것만 아래에서 따라간다
    for (const bool up : {true, false}) {
      std::vector<std::uint8_t> joined(step_z, 1);
      for (std::size_t i = 0; i < nz; ++i) {
        std::uint8_t* const layer_of = &label[(up ? i : nz - 1 - i) * step_z];
        for (std::size_t c = 0; c < step_z; ++c)
          if ((joined[c] = joined[c] && !(layer_of[c] & 1)) != 0) layer_of[c] |= kDone | kBase;
      }
    }
    const std::size_t tall = static_cast<std::size_t>(std::ceil(0.5 / static_cast<double>(voxels.voxel_size)));
    std::vector<std::uint32_t> run(step_z, 0);
    for (std::size_t z = 0; z < nz; ++z)
      for (std::size_t c = 0; c < step_z; ++c) {
        run[c] = label[c + z * step_z] & 1 ? run[c] + 1 : 0;
        if (run[c] == tall)
          for (std::size_t k = 0; k < tall; ++k) label[c + (z - k) * step_z] |= kDone | kBase;
        else if (run[c] > tall) label[c + z * step_z] |= kDone | kBase;
      }
    const auto edge = [&](std::size_t at) { const std::size_t x = at % nx, y = at / nx % ny, z = at / step_z; return x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz; };
    for (std::size_t from = 0; from < label.size(); ++from) {
      if (label[from] & kDone) continue;
      const std::uint8_t side = label[from] & 1;
      bool measured = false, joins = false;
      group.assign(1, from), label[from] |= kDone;
      for (std::size_t i = 0; i < group.size(); ++i) {
        const std::size_t at = group[i];
        measured = measured || (label[at] & 2) != 0;
        const bool border = edge(at);
        joins = joins || border;
        for (std::size_t k = 0; k < 6; ++k) {
          if (border) {  // 상자 밖으로 나가지 않게
            const std::size_t x = at % nx, y = at / nx % ny, z = at / step_z;
            if ((k == 0 && x + 1 == nx) || (k == 1 && x == 0) || (k == 2 && y + 1 == ny) || (k == 3 && y == 0) || (k == 4 && z + 1 == nz) || (k == 5 && z == 0)) continue;
          }
          const std::size_t to = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(at) + around[k]);
          if ((label[to] & 1) != side) continue;
          if (label[to] & kBase) joins = true;
          else if (!(label[to] & kDone)) label[to] |= kDone, group.push_back(to);
        }
      }
      if (!joins && (side == 0 ? !measured : group.size() < small))
        for (const std::size_t at : group) label[at] = static_cast<std::uint8_t>((side == 0 ? 1 : 0) | kDone);
    }
  }
  // 꼭짓점 (surface nets): 빔과 아닌 것이 섞인 정육면체마다 하나. 양 끝을 다 잰 모서리는 0 을 지나는 자리, 아니면 가운데
  const std::array<std::size_t, 8> corner{0, 1, step_y, step_y + 1, step_z, step_z + 1, step_z + step_y, step_z + step_y + 1};
  std::vector<std::uint32_t> below(step_z), layer(step_z);  // 한 층 아래 · 이 층 정육면체의 꼭짓점
  std::vector<std::uint8_t> seen, colored;
  std::vector<std::array<std::uint32_t, 3>> filled;
  for (std::size_t z = 0; z + 1 < nz; ++z) {
    std::swap(below, layer);
    for (std::size_t y = 0; y + 1 < ny; ++y)
      for (std::size_t x = 0; x + 1 < nx; ++x) {
        const std::size_t at = x + y * step_y + z * step_z;
        int empties = 0;
        for (const std::size_t c : corner) empties += label[at + c] & 1;
        if (empties == 0 || empties == 8) continue;
        std::array<const float*, 8> v{};
        for (std::size_t i = 0; i < 8; ++i)
          if (label[at + corner[i]] & 2) v[i] = voxels.at(low[0] + static_cast<int>(x + (i & 1)), low[1] + static_cast<int>(y + ((i >> 1) & 1)), low[2] + static_cast<int>(z + ((i >> 2) & 1)));
        std::array<double, 3> p{0, 0, 0}, color{0, 0, 0};
        double weight = 0.0;
        int crossings = 0;
        bool measured = true;
        for (std::size_t i = 0; i < 8; ++i) {
          for (std::size_t axis = 0; axis < 3; ++axis) {
            const std::size_t j = i | (std::size_t{1} << axis);
            if (j == i || (label[at + corner[i]] & 1) == (label[at + corner[j]] & 1)) continue;
            const bool both = v[i] != nullptr && v[j] != nullptr;
            const double t = both ? v[i][0] / (v[i][0] - v[j][0]) : 0.5;
            measured = measured && both;
            for (std::size_t k = 0; k < 3; ++k) p[k] += static_cast<double>((i >> k) & 1) + (k == axis ? t : 0.0);
            ++crossings;
          }
          if (v[i] != nullptr && v[i][5] >= 0.0F && v[i][8] > 0.0F)
            for (std::size_t k = 0; k < 3; ++k) color[k] += v[i][5 + k] * v[i][8], weight += k == 0 ? v[i][8] : 0.0F;
        }
        layer[x + y * step_y] = static_cast<std::uint32_t>(out.positions.size());
        out.positions.push_back({static_cast<float>((low[0] + static_cast<int>(x) + 0.5 + p[0] / crossings) * voxels.voxel_size), static_cast<float>((low[1] + static_cast<int>(y) + 0.5 + p[1] / crossings) * voxels.voxel_size),
                                 static_cast<float>((low[2] + static_cast<int>(z) + 0.5 + p[2] / crossings) * voxels.voxel_size)});
        seen.push_back(measured ? 1 : 0), colored.push_back(measured && weight > 0.0 ? 1 : 0);
        const std::array<float, 3> rgb = weight > 0.0 ? std::array<float, 3>{static_cast<float>(color[0] / weight), static_cast<float>(color[1] / weight), static_cast<float>(color[2] / weight)} : std::array<float, 3>{tsdf::kNoColor, 0.0F, 0.0F};
        out.colors.push_back(tsdf::shown_color(rgb.data()));
      }
    // 면: 이웃 칸 사이가 바뀌는 모서리마다 둘러싼 정육면체 넷의 네모. 앞면이 빈 쪽. 둘레 칸은 다 모름이라 둘레를 지나는 모서리는 안쪽 칸이 센다
    const auto cube = [&](std::size_t at) { return at >= z * step_z ? layer[at - z * step_z] : below[at - (z - 1) * step_z]; };
    if (z == 0) continue;
    for (std::size_t y = 1; y + 1 < ny; ++y)
      for (std::size_t x = 1; x + 1 < nx; ++x) {
        const std::size_t at = x + y * step_y + z * step_z;
        const std::array<std::size_t, 3> steps{1, step_y, step_z};
        for (std::size_t axis = 0; axis < 3; ++axis)
          for (const bool back : {true, false}) {  // 앞 (+) 은 늘, 뒤 (−) 는 이웃이 둘레 칸일 때만 (안쪽은 이웃이 센다)
            const std::array<std::size_t, 3> index{x, y, z};
            if (back && index[axis] != 1) continue;
            const std::size_t a = back ? at - steps[axis] : at, b = a + steps[axis];
            if ((label[a] & 1) == (label[b] & 1)) continue;
            const std::size_t u = steps[(axis + 1) % 3], w = steps[(axis + 2) % 3];
            std::array<std::uint32_t, 4> q{cube(a), cube(a - u), cube(a - u - w), cube(a - w)};
            if (label[a] & 1) std::swap(q[1], q[3]);
            const bool real = seen[q[0]] && seen[q[1]] && seen[q[2]] && seen[q[3]];
            if (!real) {
              const std::size_t solid = label[a] & 1 ? b : a, column = solid % step_z;
              const bool lid = axis == 2 && solid == b, shell = !inside[column];
              if ((lid || shell) && !(label[solid] & 2) && solid / step_z >= measured_top[column]) continue;
            }
            auto& to = real ? out.triangles : filled;
            to.push_back({q[0], q[1], q[2]}), to.push_back({q[0], q[2], q[3]});
          }
      }
  }
  out.filled = filled.size();
  out.triangles.insert(out.triangles.end(), filled.begin(), filled.end());
  {  // 안 낸 면만 쓰던 꼭짓점을 뺀다
    std::vector<std::uint32_t> to(out.positions.size(), 0);
    for (const auto& t : out.triangles)
      for (const auto i : t) to[i] = 1;
    std::uint32_t kept = 0;
    for (std::size_t i = 0; i < to.size(); ++i) {
      if (to[i] == 0) continue;
      out.positions[kept] = out.positions[i], out.colors[kept] = out.colors[i], seen[kept] = seen[i], colored[kept] = colored[i];
      to[i] = kept++;
    }
    out.positions.resize(kept), out.colors.resize(kept), seen.resize(kept), colored.resize(kept);
    for (auto& t : out.triangles)
      for (auto& i : t) i = to[i];
  }
  label = {};
  // 이웃 (덮은 꼭짓점의 것만): 계단을 펴고 색을 번지게 한다
  const std::size_t n = out.positions.size();
  std::vector<std::uint32_t> first(n + 1, 0), next;
  for (const auto& t : out.triangles)
    for (const auto i : t) first[i + 1] += 2;
  for (std::size_t i = 0; i < n; ++i) first[i + 1] += first[i];
  next.resize(first[n]);
  auto fill = first;
  for (const auto& t : out.triangles)
    for (std::size_t k = 0; k < 3; ++k) next[fill[t[k]]++] = t[(k + 1) % 3], next[fill[t[k]]++] = t[(k + 2) % 3];
  smooth_mesh(out, smooth, lambda, mu);
  for (int round = 0; round < 4 * smooth; ++round)  // 덮은 면만 더: 본 면은 그 자리 그대로
    for (std::size_t i = 0; i < n; ++i) {
      if (seen[i] || first[i] == first[i + 1]) continue;
      std::array<double, 3> mean{0, 0, 0};
      for (auto j = first[i]; j < first[i + 1]; ++j)
        for (std::size_t k = 0; k < 3; ++k) mean[k] += out.positions[next[j]][k];
      for (std::size_t k = 0; k < 3; ++k) out.positions[i][k] += static_cast<float>(0.5 * (mean[k] / (first[i + 1] - first[i]) - out.positions[i][k]));
    }
  recompute_normals(out);
  // 색: 본 색에서 가까운 차례로 한 번 채우고 (처음 값), 라플라스 식을 SOR 로 푼다
  std::vector<std::array<float, 3>> rgb(n);
  std::vector<std::uint32_t> front;
  std::vector<std::uint8_t> known = colored;
  for (std::size_t i = 0; i < n; ++i)
    if (known[i]) rgb[i] = {static_cast<float>(out.colors[i][0]), static_cast<float>(out.colors[i][1]), static_cast<float>(out.colors[i][2])}, front.push_back(static_cast<std::uint32_t>(i));
  for (std::size_t at = 0; at < front.size(); ++at)
    for (auto j = first[front[at]]; j < first[front[at] + 1]; ++j)
      if (const auto to = next[j]; !known[to]) known[to] = 1, rgb[to] = rgb[front[at]], front.push_back(to);
  for (int round = 0; round < 20; ++round)
    for (const auto i : front) {
      if (colored[i]) continue;
      std::array<float, 3> mean{0, 0, 0};
      for (auto j = first[i]; j < first[i + 1]; ++j)
        for (std::size_t k = 0; k < 3; ++k) mean[k] += rgb[next[j]][k];
      for (std::size_t k = 0; k < 3; ++k) rgb[i][k] += 1.8F * (mean[k] / static_cast<float>(first[i + 1] - first[i]) - rgb[i][k]);
    }
  for (const auto i : front)
    if (!colored[i])
      for (std::size_t k = 0; k < 3; ++k) out.colors[i][k] = static_cast<std::uint8_t>(std::clamp(rgb[i][k], 0.0F, 255.0F));
  {  // 본 면과 한 번도 이어지지 않은 채운 조각은 뺀다 (색도 자리도 근거가 없다)
    const auto from = out.triangles.end() - static_cast<std::ptrdiff_t>(out.filled);
    const auto kept = std::remove_if(from, out.triangles.end(), [&](const auto& t) { return !known[t[0]]; });
    out.filled -= static_cast<std::size_t>(out.triangles.end() - kept);
    out.triangles.erase(kept, out.triangles.end());
  }
  return out;
}

}  // namespace srf_point_cloud_reconstruction
