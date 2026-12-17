#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "srf_engine/math.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"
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
                        const srf_engine::msgs::Transform& map_from_camera, double stamp, bool clear_only) {
  const double size = options_.voxel_size, trunc = options_.truncation, range_max = clear_only ? 0.0 : options_.max_range;
  const double range_clear = std::max(options_.max_range, options_.clear_range);  // 이보다 가까운 측정은 그 앞을 비운다. range_max 를 넘는 것은 표면을 만들지 않는다
  try {
    if (!clear_only && options_.decay_half_life > 0.0 && last_stamp_ >= 0.0 && stamp > last_stamp_ && capacity_ > 0)
      backend_->decay(static_cast<float>(std::pow(0.5, (stamp - last_stamp_) / options_.decay_half_life)), capacity_);
    last_stamp_ = stamp;

    // 1) 방향별 가장 가까운 측정 (카메라 광학 프레임 기울기 격자 — 내부 파라미터가 필요 없다)
    double umin = 1e9, umax = -1e9, vmin = 1e9, vmax = -1e9;
    std::size_t usable_count = 0;
    const auto usable = [&](const std::array<float, 3>& p, double& range) {
      range = std::sqrt(double{p[0]} * p[0] + double{p[1]} * p[1] + double{p[2]} * p[2]);
      return std::isfinite(range) && p[2] > 0.05F && range <= range_clear;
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
    frame.clear_only = clear_only;
    frame.occluded_clear = static_cast<float>(options_.occluded_clear);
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
      if (!std::isfinite(d) || d > range_max) continue;  // 먼 측정 (비우기만) 은 새 블록을 만들지 않는다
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
      if (q.z < -radius || distance > range_clear + trunc + radius) continue;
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

TsdfMesh TsdfMap::mesh(double min_weight) const { return mesh(SurfaceNetsMesher{}, min_weight); }

TsdfMesh TsdfMap::mesh(const SurfaceMesher& mesher, double min_weight) const {
  static_assert(TsdfVoxels::kBlock == tsdf::kBlock && TsdfVoxels::kFloats == tsdf::kVoxelFloats, "TsdfVoxels 는 백엔드 칸 배치 그대로다");
  TsdfVoxels voxels;
  voxels.voxel_size = static_cast<float>(options_.voxel_size);
  voxels.min_weight = static_cast<float>(min_weight);
  voxels.show_samples = tsdf::kShowSamples;
  std::vector<int> slots;
  for (const auto& [key, slot] : blocks_) {
    (void)key;
    slots.push_back(slot);
    voxels.blocks.push_back(slot_blocks_[static_cast<std::size_t>(slot)]);
  }
  try {
    backend_->read(slots, voxels.data);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[tsdf] %s mesh 실패: %s\n", backend_name_.c_str(), error.what());
    return {};
  }
  voxels.index();
  return mesher.extract(voxels);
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
  recompute_normals(mesh);
}

void append_uncovered(TsdfSurface& live, const TsdfSurface& base, double voxel_size) {
  if (base.positions.empty() || voxel_size <= 0.0) return;
  const auto key = [&](const std::array<float, 3>& q) {
    return key_of(static_cast<std::int64_t>(std::floor(q[0] / voxel_size)), static_cast<std::int64_t>(std::floor(q[1] / voxel_size)),
                  static_cast<std::int64_t>(std::floor(q[2] / voxel_size)));
  };
  std::unordered_set<std::uint64_t> covered;
  covered.reserve(live.positions.size());
  for (const auto& p : live.positions) covered.insert(key(p));
  for (std::size_t i = 0; i < base.positions.size(); ++i) {
    if (covered.count(key(base.positions[i])) != 0) continue;
    live.positions.push_back(base.positions[i]);
    live.colors.push_back(i < base.colors.size() ? base.colors[i] : std::array<std::uint8_t, 3>{180, 180, 180});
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

void TsdfMap::clear_360(const std::vector<std::array<float, 3>>& points, const srf_engine::msgs::Transform& map_from_sensor, double stamp) {
  using V = std::array<double, 3>;
  const auto cross = [](const V& a, const V& b) { return V{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; };
  static const V forwards[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  for (const V& f : forwards) {
    const V up = std::abs(f[2]) > 0.5 ? V{1, 0, 0} : V{0, 0, 1};
    const V right = cross(f, up), down = cross(f, right);  // 광학 프레임: x 오른쪽 · y 아래 · z 앞 (x × y = z)
    std::vector<std::array<float, 3>> face;
    for (const auto& p : points) {
      const double x = right[0] * p[0] + right[1] * p[1] + right[2] * p[2], y = down[0] * p[0] + down[1] * p[1] + down[2] * p[2],
                   z = f[0] * p[0] + f[1] * p[1] + f[2] * p[2];
      if (z > 0.0 && z >= std::abs(x) && z >= std::abs(y)) face.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)});
    }
    if (face.empty()) continue;
    // sensor_from_face 회전 = 열 (right, down, f) → 사원수
    const double m00 = right[0], m01 = down[0], m02 = f[0], m10 = right[1], m11 = down[1], m12 = f[1], m20 = right[2], m21 = down[2], m22 = f[2];
    srf_engine::msgs::Transform sensor_from_face;
    const double trace = m00 + m11 + m22;
    auto& q = sensor_from_face.rotation;
    if (trace > 0) {
      const double s = 0.5 / std::sqrt(trace + 1.0);
      q.w = 0.25 / s, q.x = (m21 - m12) * s, q.y = (m02 - m20) * s, q.z = (m10 - m01) * s;
    } else if (m00 > m11 && m00 > m22) {
      const double s = 2.0 * std::sqrt(1.0 + m00 - m11 - m22);
      q.w = (m21 - m12) / s, q.x = 0.25 * s, q.y = (m01 + m10) / s, q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
      const double s = 2.0 * std::sqrt(1.0 + m11 - m00 - m22);
      q.w = (m02 - m20) / s, q.x = (m01 + m10) / s, q.y = 0.25 * s, q.z = (m12 + m21) / s;
    } else {
      const double s = 2.0 * std::sqrt(1.0 + m22 - m00 - m11);
      q.w = (m10 - m01) / s, q.x = (m02 + m20) / s, q.y = (m12 + m21) / s, q.z = 0.25 * s;
    }
    integrate(face, {}, srf_engine::math::compose(map_from_sensor, sensor_from_face), stamp, true);
  }
}

void add_lidar_misses(std::vector<std::array<float, 3>>& points, double range, double min_deg, double max_deg, double ring_deg) {
  constexpr double kDeg = 180.0 / M_PI;
  const double kRing = ring_deg;
  if (kRing <= 0.0) return;
  const int rows = static_cast<int>(std::floor((max_deg - min_deg) / kRing)) + 1;
  if (rows <= 0 || range <= 0.0) return;
  std::vector<char> hit(static_cast<std::size_t>(rows) * 360, 0);
  for (const auto& p : points) {
    const double elevation = std::atan2(p[2], std::hypot(p[0], p[1])) * kDeg;
    const long row = std::lround((elevation - min_deg) / kRing);
    if (row < 0 || row >= rows) continue;
    const int col = static_cast<int>(std::floor(std::atan2(p[1], p[0]) * kDeg + 360.0)) % 360;
    for (int d = -1; d <= 1; ++d) hit[static_cast<std::size_t>(row) * 360 + static_cast<std::size_t>((col + d + 360) % 360)] = 1;  // 맞은 점 옆 칸도: 그 사이로 지우지 않는다
  }
  for (int row = 0; row < rows; ++row)
    for (int col = 0; col < 360; ++col) {
      if (hit[static_cast<std::size_t>(row) * 360 + static_cast<std::size_t>(col)]) continue;
      const double e = (min_deg + kRing * row) / kDeg, a = (col + 0.5) / kDeg;
      points.push_back({static_cast<float>(range * std::cos(e) * std::cos(a)), static_cast<float>(range * std::cos(e) * std::sin(a)),
                        static_cast<float>(range * std::sin(e))});
    }
}

}  // namespace srf_point_cloud_reconstruction
