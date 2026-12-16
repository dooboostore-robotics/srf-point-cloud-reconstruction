#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <unordered_map>

#include "srf_engine/math.hpp"
#include "tsdf_backend.hpp"

namespace srf_point_cloud_reconstruction {
namespace {

constexpr std::int64_t kBias = 1 << 20, kMask = (1 << 21) - 1;  // 블록 번호 각 21 비트

std::uint64_t key_of(std::int64_t x, std::int64_t y, std::int64_t z) {
  return (static_cast<std::uint64_t>((x + kBias) & kMask) << 42) | (static_cast<std::uint64_t>((y + kBias) & kMask) << 21) |
         static_cast<std::uint64_t>((z + kBias) & kMask);
}

constexpr double kMinStep = 0.001;  // 방향 격자 한 칸의 하한 (기울기)
constexpr int kMaxCells = 1024;  // 한 변 상한 (넓은 화각이면 칸을 키운다)

std::unique_ptr<tsdf::TsdfBackend> choose_backend(const std::string& want, std::string& log) {
  if (want != "auto" && want != "cuda" && want != "gpu" && want != "mps" && want != "cpu") log += "device '" + want + "' 는 모른다 (auto 로) · ";
#ifdef SRF_POINT_CLOUD_RECONSTRUCTION_HAS_OPENCL
  if (want != "cpu") {
    if (auto backend = tsdf::make_opencl_backend(want == "cuda" || want == "gpu" || want == "mps" ? want : "auto", log)) return backend;
  }
#else
  if (want != "cpu" && want != "auto") log += want + ": OpenCL 없이 빌드됐다 · ";
#endif
  if (want != "cpu" && want != "auto") log += "cpu 로";
  return tsdf::make_cpu_backend();
}

}  // namespace

TsdfMap::TsdfMap(TsdfOptions options) : options_(std::move(options)) {
  std::string log;
  backend_ = choose_backend(options_.device, log);
  backend_name_ = backend_->name();
  if (!log.empty()) std::fprintf(stderr, "[tsdf] %s → %s\n", log.c_str(), backend_name_.c_str());
}

TsdfMap::~TsdfMap() = default;

void TsdfMap::integrate(const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>& colors,
                        const srf_engine::msgs::Transform& map_from_camera, double stamp) {
  const double size = options_.voxel_size, trunc = options_.truncation, range_max = options_.max_range;
  try {
    if (options_.decay_half_life > 0.0 && last_stamp_ >= 0.0 && stamp > last_stamp_ && capacity_ > 0)
      backend_->decay(static_cast<float>(std::pow(0.5, (stamp - last_stamp_) / options_.decay_half_life)), capacity_);
    last_stamp_ = stamp;

    // 1) 방향별 가장 가까운 측정 (카메라 광학 프레임 기울기 격자 — 내부 파라미터가 필요 없다)
    double umin = 1e9, umax = -1e9, vmin = 1e9, vmax = -1e9;
    std::size_t usable_count = 0;
    const auto usable = [&](const std::array<float, 3>& p, double& range) {
      range = std::sqrt(double{p[0]} * p[0] + double{p[1]} * p[1] + double{p[2]} * p[2]);
      return std::isfinite(range) && p[2] > 0.05F && range <= range_max;
    };
    for (const auto& p : points) {
      double range = 0.0;
      if (!usable(p, range)) continue;
      const double u = p[0] / p[2], v = p[1] / p[2];
      umin = std::min(umin, u), umax = std::max(umax, u), vmin = std::min(vmin, v), vmax = std::max(vmax, v);
      ++usable_count;
    }
    if (umin > umax) return;  // 쓸 측정이 없다: 아무것도 바꾸지 않는다
    // 격자 한 칸 = 점 간격의 1.5 배 (칸마다 점 두어 개): 측정이 있는 곳은 칸이 다 차고, 빈 칸은 진짜 구멍 (depth 0 · 그리퍼) 이다
    const double spacing = std::sqrt(std::max(1e-12, (umax - umin) * (vmax - vmin)) / static_cast<double>(usable_count));
    tsdf::TsdfFrame frame;
    const double step = std::max({kMinStep, 1.5 * spacing, (umax - umin) / (kMaxCells - 1), (vmax - vmin) / (kMaxCells - 1)});
    frame.u0 = static_cast<float>(umin), frame.v0 = static_cast<float>(vmin), frame.step = static_cast<float>(step);
    frame.cols = static_cast<int>((umax - umin) / step) + 1, frame.rows = static_cast<int>((vmax - vmin) / step) + 1;
    const std::size_t cells = static_cast<std::size_t>(frame.cols) * static_cast<std::size_t>(frame.rows);
    frame.nearest.assign(cells, std::numeric_limits<float>::infinity());
    frame.point.assign(cells * 3, 0.0F);
    frame.color.assign(cells * 3, 160.0F);
    frame.voxel_size = static_cast<float>(size), frame.truncation = static_cast<float>(trunc), frame.max_weight = static_cast<float>(options_.max_weight);
    frame.depth_noise = static_cast<float>(options_.depth_noise);
    for (std::size_t i = 0; i < points.size(); ++i) {
      const auto& p = points[i];
      double range = 0.0;
      if (!usable(p, range)) continue;
      const int col = static_cast<int>((p[0] / p[2] - umin) / step), row = static_cast<int>((p[1] / p[2] - vmin) / step);
      const std::size_t at = static_cast<std::size_t>(std::clamp(row, 0, frame.rows - 1)) * static_cast<std::size_t>(frame.cols) +
                             static_cast<std::size_t>(std::clamp(col, 0, frame.cols - 1));
      if (range >= frame.nearest[at]) continue;
      frame.nearest[at] = static_cast<float>(range);
      const auto w = srf_engine::math::apply(map_from_camera, srf_engine::msgs::Vector3{p[0], p[1], p[2]});
      frame.point[at * 3] = static_cast<float>(w.x), frame.point[at * 3 + 1] = static_cast<float>(w.y), frame.point[at * 3 + 2] = static_cast<float>(w.z);
      if (i < colors.size())
        for (int k = 0; k < 3; ++k) frame.color[at * 3 + static_cast<std::size_t>(k)] = colors[i][static_cast<std::size_t>(k)];
    }
    const auto camera_from_map = srf_engine::math::inverse(map_from_camera);
    for (int col = 0; col < 3; ++col) {
      const auto axis = srf_engine::math::rotate(camera_from_map.rotation, {col == 0 ? 1.0 : 0.0, col == 1 ? 1.0 : 0.0, col == 2 ? 1.0 : 0.0});
      frame.camera_from_map[col] = static_cast<float>(axis.x), frame.camera_from_map[4 + col] = static_cast<float>(axis.y),
      frame.camera_from_map[8 + col] = static_cast<float>(axis.z);
    }
    frame.camera_from_map[3] = static_cast<float>(camera_from_map.translation.x);
    frame.camera_from_map[7] = static_cast<float>(camera_from_map.translation.y);
    frame.camera_from_map[11] = static_cast<float>(camera_from_map.translation.z);

    // 2) 측정점마다 광선을 따라 표면 앞뒤 truncation 의 블록을 만든다 (표면 둘레에만 칸이 생긴다)
    const double block = size * tsdf::kBlock;
    const auto origin = map_from_camera.translation;
    std::vector<int> fresh;
    for (std::size_t at = 0; at < cells; ++at) {
      const float d = frame.nearest[at];
      if (!std::isfinite(d)) continue;
      const double px = frame.point[at * 3], py = frame.point[at * 3 + 1], pz = frame.point[at * 3 + 2];
      const double ux = (px - origin.x) / d, uy = (py - origin.y) / d, uz = (pz - origin.z) / d;
      std::uint64_t last = ~0ULL;
      for (double t = std::max(0.0, d - trunc); t <= d + trunc + 1e-9; t += size) {
        const auto bx = static_cast<std::int64_t>(std::floor((origin.x + ux * t) / block));
        const auto by = static_cast<std::int64_t>(std::floor((origin.y + uy * t) / block));
        const auto bz = static_cast<std::int64_t>(std::floor((origin.z + uz * t) / block));
        const std::uint64_t key = key_of(bx, by, bz);
        if (key == last) continue;
        last = key;
        if (blocks_.count(key) != 0) continue;
        int slot = 0;
        if (!free_slots_.empty()) {
          slot = free_slots_.back();
          free_slots_.pop_back();
        } else {
          slot = static_cast<int>(blocks_.size());
          if (slot >= capacity_) {
            capacity_ = std::max(1024, capacity_ * 2);
            backend_->resize(capacity_);
            slot_blocks_.resize(static_cast<std::size_t>(capacity_));
          }
        }
        blocks_[key] = slot;
        slot_blocks_[static_cast<std::size_t>(slot)] = {static_cast<int>(bx), static_cast<int>(by), static_cast<int>(bz)};
        fresh.push_back(slot);
      }
    }
    if (!fresh.empty()) backend_->reset(fresh);

    // 3) 시야 안 블록 (카메라 앞 · 거리 안 · 측정 격자에 걸치는 것) 의 칸을 장치가 갱신한다
    const double radius = block * std::sqrt(3.0) / 2.0;
    std::vector<int> slots;
    std::vector<std::array<int, 3>> indices;
    std::vector<std::uint64_t> keys;
    for (const auto& [key, slot] : blocks_) {
      const auto& b = slot_blocks_[static_cast<std::size_t>(slot)];
      const auto q = srf_engine::math::apply(camera_from_map, srf_engine::msgs::Vector3{(b[0] + 0.5) * block, (b[1] + 0.5) * block, (b[2] + 0.5) * block});
      const double distance = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
      if (q.z < -radius || distance > range_max + trunc + radius) continue;
      if (q.z > radius) {  // 카메라에서 떨어진 블록: 측정 격자 밖이면 볼 일이 없다
        const double margin = radius / (q.z - radius) + step;
        const double u = q.x / q.z, v = q.y / q.z;
        if (u < umin - margin || u > umax + margin || v < vmin - margin || v > vmax + margin) continue;
      }
      slots.push_back(slot);
      indices.push_back(b);
      keys.push_back(key);
    }
    std::vector<std::uint8_t> empty;
    backend_->integrate(frame, slots, indices, empty);
    for (std::size_t i = 0; i < keys.size() && i < empty.size(); ++i) {
      if (empty[i] == 0) continue;  // 남은 칸이 없는 블록은 지도에서 뺀다
      blocks_.erase(keys[i]);
      free_slots_.push_back(slots[i]);
    }
  } catch (const std::exception& error) {  // 장치가 도중에 실패: cpu 로 바꾸고 처음부터 (지도는 잃는다)
    std::fprintf(stderr, "[tsdf] %s 실패 (%s) → cpu 로 처음부터\n", backend_name_.c_str(), error.what());
    backend_ = tsdf::make_cpu_backend();
    backend_name_ = backend_->name();
    blocks_.clear(), slot_blocks_.clear(), free_slots_.clear();
    capacity_ = 0;
  }
}

TsdfSurface TsdfMap::surface(double min_weight) const {
  std::vector<int> slots;
  std::vector<std::array<int, 3>> indices;
  slots.reserve(blocks_.size());
  indices.reserve(blocks_.size());
  for (const auto& [key, slot] : blocks_) {
    (void)key;
    slots.push_back(slot);
    indices.push_back(slot_blocks_[static_cast<std::size_t>(slot)]);
  }
  try {
    return backend_->surface(slots, indices, static_cast<float>(min_weight), static_cast<float>(options_.voxel_size));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[tsdf] %s surface 실패: %s\n", backend_name_.c_str(), error.what());
    return {};
  }
}

TsdfMesh TsdfMap::mesh(double min_weight) const {
  TsdfMesh out;
  std::vector<int> slots;
  std::vector<std::array<int, 3>> indices;
  for (const auto& [key, slot] : blocks_) {
    (void)key;
    slots.push_back(slot);
    indices.push_back(slot_blocks_[static_cast<std::size_t>(slot)]);
  }
  std::vector<float> data;
  try {
    backend_->read(slots, data);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[tsdf] %s mesh 실패: %s\n", backend_name_.c_str(), error.what());
    return out;
  }
  std::unordered_map<std::uint64_t, std::size_t> where;  // 블록 번호 → indices 의 자리
  where.reserve(indices.size());
  for (std::size_t i = 0; i < indices.size(); ++i) where[key_of(indices[i][0], indices[i][1], indices[i][2])] = i;
  const auto floor_div = [](int v) { return v >= 0 ? v / tsdf::kBlock : -((-v + tsdf::kBlock - 1) / tsdf::kBlock); };
  const float min_w = static_cast<float>(min_weight), size = static_cast<float>(options_.voxel_size);
  // 칸 (전체 번호) 의 값 — 없거나 덜 본 칸은 nullptr. [0] 거리 · [1] 가중치 · [5..7] 색 · [8] 모습 가중치
  const auto at = [&](int x, int y, int z) -> const float* {
    const int bx = floor_div(x), by = floor_div(y), bz = floor_div(z);
    const auto found = where.find(key_of(bx, by, bz));
    if (found == where.end()) return nullptr;
    const int k = (x - bx * tsdf::kBlock) + (y - by * tsdf::kBlock) * tsdf::kBlock + (z - bz * tsdf::kBlock) * tsdf::kBlock * tsdf::kBlock;
    const float* v = &data[(found->second * tsdf::kBlockVoxels + static_cast<std::size_t>(k)) * tsdf::kVoxelFloats];
    return v[1] >= min_w ? v : nullptr;
  };
  // 1) 꼭짓점: 칸 8 개 (정육면체, 가장 작은 모서리 칸 번호로 부른다) 의 거리 부호가 섞였으면 0 을 지나는 모서리 자리의 평균
  std::unordered_map<std::uint64_t, std::uint32_t> vertex_of;
  const auto cube_vertex = [&](int x, int y, int z) -> std::int64_t {
    const auto found = vertex_of.find(key_of(x, y, z));
    return found == vertex_of.end() ? -1 : static_cast<std::int64_t>(found->second);
  };
  for (std::size_t b = 0; b < indices.size(); ++b)
    for (int k = 0; k < tsdf::kBlockVoxels; ++k) {
      const int x = indices[b][0] * tsdf::kBlock + k % tsdf::kBlock, y = indices[b][1] * tsdf::kBlock + (k / tsdf::kBlock) % tsdf::kBlock,
                z = indices[b][2] * tsdf::kBlock + k / (tsdf::kBlock * tsdf::kBlock);
      std::array<const float*, 8> c{};
      bool complete = true, inside = false, outside = false;
      float seen = 0.0F;
      for (int i = 0; i < 8 && complete; ++i) {
        c[static_cast<std::size_t>(i)] = at(x + (i & 1), y + ((i >> 1) & 1), z + ((i >> 2) & 1));
        if (c[static_cast<std::size_t>(i)] == nullptr) {
          complete = false;
          break;
        }
        (c[static_cast<std::size_t>(i)][0] < 0.0F ? inside : outside) = true;
        seen = std::max(seen, c[static_cast<std::size_t>(i)][8]);
      }
      if (!complete || !inside || !outside || seen < tsdf::kShowSamples) continue;  // 표면이 안 지난다 · 꿰뚫어 봐 숨은 모습
      float px = 0, py = 0, pz = 0, r = 0, g = 0, bl = 0, w = 0;
      int crossings = 0;
      for (int i = 0; i < 8; ++i)
        for (int axis = 0; axis < 3; ++axis) {
          const int j = i | (1 << axis);
          if (j == i) continue;
          const float a = c[static_cast<std::size_t>(i)][0], d = c[static_cast<std::size_t>(j)][0];
          if ((a < 0.0F) == (d < 0.0F)) continue;
          const float t = a / (a - d);
          px += static_cast<float>(i & 1) + (axis == 0 ? t : 0.0F);
          py += static_cast<float>((i >> 1) & 1) + (axis == 1 ? t : 0.0F);
          pz += static_cast<float>((i >> 2) & 1) + (axis == 2 ? t : 0.0F);
          ++crossings;
        }
      for (const float* v : c) {  // 색: 모습 가중치로 (꿰뚫어 본 칸의 옛 색은 덜)
        r += v[5] * v[8], g += v[6] * v[8], bl += v[7] * v[8], w += v[8];
      }
      float gx = 0, gy = 0, gz = 0;  // 거리 기울기 = 빈 쪽 (카메라 쪽)
      for (int i = 0; i < 8; ++i) {
        const float s = c[static_cast<std::size_t>(i)][0];
        gx += (i & 1) ? s : -s, gy += ((i >> 1) & 1) ? s : -s, gz += ((i >> 2) & 1) ? s : -s;
      }
      const float n = std::sqrt(gx * gx + gy * gy + gz * gz);
      vertex_of[key_of(x, y, z)] = static_cast<std::uint32_t>(out.positions.size());
      out.positions.push_back({(static_cast<float>(x) + 0.5F + px / static_cast<float>(crossings)) * size,
                               (static_cast<float>(y) + 0.5F + py / static_cast<float>(crossings)) * size,
                               (static_cast<float>(z) + 0.5F + pz / static_cast<float>(crossings)) * size});
      out.normals.push_back(n > 0.0F ? std::array<float, 3>{gx / n, gy / n, gz / n} : std::array<float, 3>{0, 0, 1});
      const auto byte = [](float v) { return static_cast<std::uint8_t>(std::clamp(v, 0.0F, 255.0F)); };
      out.colors.push_back(w > 0.0F ? std::array<std::uint8_t, 3>{byte(r / w), byte(g / w), byte(bl / w)} : std::array<std::uint8_t, 3>{128, 128, 128});
    }
  // 2) 삼각형: 이웃 칸 사이 (축 하나) 부호가 바뀌면 그 모서리를 둘러싼 정육면체 4 개의 꼭짓점을 네모로
  for (std::size_t b = 0; b < indices.size(); ++b)
    for (int k = 0; k < tsdf::kBlockVoxels; ++k) {
      const int x = indices[b][0] * tsdf::kBlock + k % tsdf::kBlock, y = indices[b][1] * tsdf::kBlock + (k / tsdf::kBlock) % tsdf::kBlock,
                z = indices[b][2] * tsdf::kBlock + k / (tsdf::kBlock * tsdf::kBlock);
      const float* v0 = at(x, y, z);
      if (v0 == nullptr) continue;
      for (int axis = 0; axis < 3; ++axis) {
        const float* v1 = at(x + (axis == 0), y + (axis == 1), z + (axis == 2));
        if (v1 == nullptr || (v0[0] < 0.0F) == (v1[0] < 0.0F)) continue;
        const int ub = (axis + 1) % 3, uc = (axis + 2) % 3;  // 모서리를 둘러싼 두 축
        std::array<std::int64_t, 4> q{};
        bool all = true;
        for (int i = 0; i < 4 && all; ++i) {
          std::array<int, 3> p{x, y, z};
          p[static_cast<std::size_t>(ub)] -= (i == 1 || i == 2) ? 1 : 0;
          p[static_cast<std::size_t>(uc)] -= (i >= 2) ? 1 : 0;
          q[static_cast<std::size_t>(i)] = cube_vertex(p[0], p[1], p[2]);
          all = q[static_cast<std::size_t>(i)] >= 0;
        }
        if (!all) continue;
        // 앞면이 빈 쪽을 보게: v0 이 빈 쪽 (거리 +) 이면 축 반대 방향이 빈 쪽
        const bool flip = v0[0] >= 0.0F;
        const auto tri = [&](std::int64_t a, std::int64_t bb, std::int64_t cc) {
          out.triangles.push_back(flip ? std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(cc), static_cast<std::uint32_t>(bb)}
                                       : std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(bb), static_cast<std::uint32_t>(cc)});
        };
        tri(q[0], q[1], q[2]);
        tri(q[0], q[2], q[3]);
      }
    }
  return out;
}

void smooth_mesh(TsdfMesh& mesh, int iterations, double lambda, double mu) {
  const std::size_t n = mesh.positions.size();
  if (iterations <= 0 || n == 0) return;
  std::vector<std::vector<std::uint32_t>> neighbors(n);
  for (const auto& t : mesh.triangles)
    for (int k = 0; k < 3; ++k) {
      const auto a = t[static_cast<std::size_t>(k)], b = t[static_cast<std::size_t>((k + 1) % 3)];
      neighbors[a].push_back(b);
      neighbors[b].push_back(a);
    }
  for (auto& list : neighbors) {
    std::sort(list.begin(), list.end());
    list.erase(std::unique(list.begin(), list.end()), list.end());
  }
  std::vector<std::array<float, 3>> next(n);
  const auto step = [&](float factor) {
    for (std::size_t i = 0; i < n; ++i) {
      next[i] = mesh.positions[i];
      if (neighbors[i].empty()) continue;
      std::array<float, 3> mean{0, 0, 0};
      for (const auto j : neighbors[i])
        for (int k = 0; k < 3; ++k) mean[static_cast<std::size_t>(k)] += mesh.positions[j][static_cast<std::size_t>(k)];
      for (int k = 0; k < 3; ++k) {
        const auto kk = static_cast<std::size_t>(k);
        next[i][kk] += factor * (mean[kk] / static_cast<float>(neighbors[i].size()) - mesh.positions[i][kk]);
      }
    }
    mesh.positions.swap(next);
  };
  for (int i = 0; i < iterations; ++i) {
    step(static_cast<float>(lambda));
    step(static_cast<float>(mu));
  }
  // 법선: 붙은 삼각형 법선의 (넓이) 합 — 삼각형은 앞면이 빈 쪽을 본다
  std::vector<std::array<float, 3>> normals(n, std::array<float, 3>{0, 0, 0});
  for (const auto& t : mesh.triangles) {
    const auto& a = mesh.positions[t[0]];
    const auto& b = mesh.positions[t[1]];
    const auto& c = mesh.positions[t[2]];
    const std::array<float, 3> u{b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const std::array<float, 3> f{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    for (const auto i : t)
      for (int k = 0; k < 3; ++k) normals[i][static_cast<std::size_t>(k)] += f[static_cast<std::size_t>(k)];
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto& f = normals[i];
    const float length = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    if (length > 0.0F) mesh.normals[i] = {f[0] / length, f[1] / length, f[2] / length};
  }
}

void smooth_surface(TsdfSurface& surface, double voxel_size, int iterations, double lambda, double mu) {
  auto& p = surface.positions;
  const std::size_t n = p.size();
  if (iterations <= 0 || n == 0 || voxel_size <= 0.0) return;
  const auto cell = [&](const std::array<float, 3>& q) {
    return std::array<std::int64_t, 3>{static_cast<std::int64_t>(std::floor(q[0] / voxel_size)), static_cast<std::int64_t>(std::floor(q[1] / voxel_size)),
                                       static_cast<std::int64_t>(std::floor(q[2] / voxel_size))};
  };
  std::unordered_map<std::uint64_t, std::uint32_t> index;  // 칸 → 점 (칸마다 점 하나)
  index.reserve(n);
  std::vector<std::array<std::int64_t, 3>> cells(n);
  for (std::size_t i = 0; i < n; ++i) {
    cells[i] = cell(p[i]);
    index[key_of(cells[i][0], cells[i][1], cells[i][2])] = static_cast<std::uint32_t>(i);
  }
  std::vector<std::vector<std::uint32_t>> neighbors(n);  // 처음 칸으로 한 번 정한다 (다듬는 동안 칸을 넘어도 이웃은 그대로)
  for (std::size_t i = 0; i < n; ++i)
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx == 0 && dy == 0 && dz == 0) continue;
          const auto found = index.find(key_of(cells[i][0] + dx, cells[i][1] + dy, cells[i][2] + dz));
          if (found != index.end() && found->second != i) neighbors[i].push_back(found->second);
        }
  std::vector<std::array<float, 3>> next(n);
  const auto step = [&](float factor) {
    for (std::size_t i = 0; i < n; ++i) {
      next[i] = p[i];
      if (neighbors[i].empty()) continue;
      std::array<float, 3> mean{0, 0, 0};
      for (const auto j : neighbors[i])
        for (std::size_t k = 0; k < 3; ++k) mean[k] += p[j][k];
      for (std::size_t k = 0; k < 3; ++k) next[i][k] += factor * (mean[k] / static_cast<float>(neighbors[i].size()) - p[i][k]);
    }
    p.swap(next);
  };
  for (int i = 0; i < iterations; ++i) {
    step(static_cast<float>(lambda));
    step(static_cast<float>(mu));
  }
}

}  // namespace srf_point_cloud_reconstruction
