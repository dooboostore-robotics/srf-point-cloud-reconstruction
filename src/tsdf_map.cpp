#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

#include "srf_engine/math.hpp"
#include "srf_point_cloud_reconstruction/free_space.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"
#include "tsdf_backend.hpp"

namespace srf_point_cloud_reconstruction {
namespace {

constexpr std::int64_t kBias = 1 << 20, kMask = (1 << 21) - 1;  // 블록 번호 각 21 비트

std::uint64_t key_of(std::int64_t x, std::int64_t y, std::int64_t z) {
  return (static_cast<std::uint64_t>((x + kBias) & kMask) << 42) | (static_cast<std::uint64_t>((y + kBias) & kMask) << 21) |
         static_cast<std::uint64_t>((z + kBias) & kMask);
}

std::array<int, 3> block_of(std::uint64_t key) {  // key_of 를 거꾸로
  const auto part = [key](int shift) { return static_cast<int>(static_cast<std::int64_t>((key >> shift) & static_cast<std::uint64_t>(kMask)) - kBias); };
  return {part(42), part(21), part(0)};
}

constexpr double kMinStep = 0.001;  // 방향 격자 한 칸의 하한 (기울기)
constexpr int kMaxCells = 1024;  // 한 변 상한 (넓은 화각이면 칸을 키운다)

std::unique_ptr<tsdf::TsdfBackend> choose_backend(const std::string& want, std::string& log) {
  if (tsdf::backend_for_tests) return tsdf::backend_for_tests();
  if (want != "auto" && want != "cuda" && want != "gpu" && want != "mps" && want != "cpu") log += "device '" + want + "' 는 모른다 (auto 로) · ";
#ifdef SRF_ENGINE_HAS_OPENCL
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
  if (on_cpu() && (options_.device != "auto" || log.find("실패") != std::string::npos)) fault_ = log;  // auto 인데 GPU 가 없는 기계는 탈이 아니다
}

bool TsdfMap::on_cpu() const { return backend_name_.starts_with("cpu"); }

// 쌓은 것을 읽어 cpu 로 옮긴다. fresh: 아직 쓰레기 값인 슬롯의 블록은 빼고 (그 장을 다시 쌓을 때 생긴다)
void TsdfMap::move_to_cpu(const std::vector<int>& fresh) {
  for (const int slot : fresh) {
    const auto& b = slot_blocks_[static_cast<std::size_t>(slot)];
    blocks_.erase(key_of(b[0], b[1], b[2]));
  }
  auto kept = voxels();
  if (kept.blocks.size() != blocks_.size()) {  // 못 읽었다
    ++revision_;
    for (const auto& [key, slot] : blocks_) changed_[key] = revision_;
  }
  blocks_.clear(), free_slots_.clear();
  slot_blocks_ = std::move(kept.blocks);
  for (const auto& b : slot_blocks_) blocks_.emplace(key_of(b[0], b[1], b[2]), static_cast<int>(blocks_.size()));
  capacity_ = static_cast<int>(slot_blocks_.size());
  backend_ = tsdf::make_cpu_backend(std::move(kept.data));
  backend_name_ = backend_->name();
}

TsdfMap::~TsdfMap() = default;

void TsdfMap::carve_free_space(bool on) {
  if (on == (space_ != nullptr)) return;
  space_ = on ? std::make_unique<FreeSpace>(2.0 * options_.voxel_size) : nullptr;
}

void TsdfMap::integrate(const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>& colors,
                        const srf_engine::msgs::Transform& map_from_camera, double stamp, bool clear_only) {
  integrate(view(points, colors), map_from_camera, stamp, clear_only);
}

// 방향별 가장 가까운 측정 (카메라 광학 프레임 기울기 격자 — 내부 파라미터가 필요 없다)
TsdfView TsdfMap::view(const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>& colors) const {
  const double range_clear = std::max(options_.max_range, options_.clear_range);  // 이보다 가까운 측정은 그 앞을 비운다
  TsdfView out;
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
  if (umin > umax) return out;  // 쓸 측정이 없다
  // 격자 한 칸 = 점 간격의 1.5 배 (칸마다 점 두어 개): 측정이 있는 곳은 칸이 다 차고, 빈 칸은 진짜 구멍 (depth 0 · 그리퍼) 이다
  const double spacing = std::sqrt(std::max(1e-12, (umax - umin) * (vmax - vmin)) / static_cast<double>(usable_count));
  const double step = std::max({kMinStep, 1.5 * spacing, (umax - umin) / (kMaxCells - 1), (vmax - vmin) / (kMaxCells - 1)});
  out.u0 = static_cast<float>(umin), out.v0 = static_cast<float>(vmin), out.step = static_cast<float>(step);
  out.cols = static_cast<int>((umax - umin) / step) + 1, out.rows = static_cast<int>((vmax - vmin) / step) + 1;
  const std::size_t cells = static_cast<std::size_t>(out.cols) * static_cast<std::size_t>(out.rows);
  out.points.assign(cells, std::array<float, 3>{0.0F, 0.0F, 0.0F});
  out.colors.assign(cells, std::array<std::uint8_t, 3>{0, 0, 0});
  std::vector<double> nearest(cells, std::numeric_limits<double>::infinity());
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto& p = points[i];
    double range = 0.0;
    if (!usable(p, range)) continue;
    const int col = static_cast<int>((p[0] / p[2] - umin) / step), row = static_cast<int>((p[1] / p[2] - vmin) / step);
    const std::size_t at = static_cast<std::size_t>(std::clamp(row, 0, out.rows - 1)) * static_cast<std::size_t>(out.cols) + static_cast<std::size_t>(std::clamp(col, 0, out.cols - 1));
    if (range >= nearest[at]) continue;
    nearest[at] = range, out.points[at] = p, out.colors[at] = i < colors.size() ? colors[i] : std::array<std::uint8_t, 3>{0, 0, 0};
  }
  return out;
}

std::vector<std::uint8_t> TsdfView::pack() const {
  const std::array<float, 5> head{u0, v0, step, static_cast<float>(cols), static_cast<float>(rows)};
  std::vector<std::uint8_t> out(sizeof(head) + (points.size() + 7) / 8, 0);
  std::memcpy(out.data(), head.data(), sizeof(head));
  for (std::size_t at = 0; at < points.size(); ++at) {
    const auto& p = points[at];
    if (p[2] <= 0.0F) continue;
    out[sizeof(head) + at / 8] |= static_cast<std::uint8_t>(1U << (at % 8));
    const auto part = [&](float slope, float from, std::size_t cell) { return static_cast<unsigned>(std::clamp(((slope - from) / step - static_cast<float>(cell)) * 16.0F, 0.0F, 15.0F)); };
    const std::size_t width = static_cast<std::size_t>(cols);
    const auto mm = static_cast<unsigned>(std::clamp(std::lround(1000.0F * std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])), 1L, 65535L));
    out.insert(out.end(), {static_cast<std::uint8_t>(mm & 255U), static_cast<std::uint8_t>(mm >> 8U), static_cast<std::uint8_t>(part(p[0] / p[2], u0, at % width) << 4U | part(p[1] / p[2], v0, at / width)),
                           colors[at][0], colors[at][1], colors[at][2]});
  }
  out.shrink_to_fit();
  return out;
}

TsdfView TsdfView::unpack(const std::vector<std::uint8_t>& bytes) {
  TsdfView out;
  std::array<float, 5> head{};
  if (bytes.size() < sizeof(head)) return out;
  std::memcpy(head.data(), bytes.data(), sizeof(head));
  out.u0 = head[0], out.v0 = head[1], out.step = head[2], out.cols = static_cast<int>(head[3]), out.rows = static_cast<int>(head[4]);
  const std::size_t cells = static_cast<std::size_t>(out.cols) * static_cast<std::size_t>(out.rows), width = static_cast<std::size_t>(out.cols);
  out.points.assign(cells, std::array<float, 3>{0.0F, 0.0F, 0.0F});
  out.colors.assign(cells, std::array<std::uint8_t, 3>{0, 0, 0});
  std::size_t next = sizeof(head) + (cells + 7) / 8;
  for (std::size_t at = 0; at < cells && next + 6 <= bytes.size(); ++at) {
    if (!(bytes[sizeof(head) + at / 8] >> (at % 8) & 1U)) continue;
    const std::uint8_t* b = &bytes[next];
    next += 6;
    const float u = out.u0 + (static_cast<float>(at % width) + (static_cast<float>(b[2] >> 4U) + 0.5F) / 16.0F) * out.step, v = out.v0 + (static_cast<float>(at / width) + (static_cast<float>(b[2] & 15U) + 0.5F) / 16.0F) * out.step;
    const float z = static_cast<float>(b[0] | b[1] << 8U) / 1000.0F / std::sqrt(1.0F + u * u + v * v);
    out.points[at] = {u * z, v * z, z}, out.colors[at] = {b[3], b[4], b[5]};
  }
  return out;
}

tsdf::TsdfFrame TsdfMap::frame_of(const TsdfView& view, const srf_engine::msgs::Transform& map_from_camera, bool clear_only) const {
  const std::size_t cells = view.points.size();
  tsdf::TsdfFrame frame;
  frame.u0 = view.u0, frame.v0 = view.v0, frame.step = view.step, frame.cols = view.cols, frame.rows = view.rows;
  frame.nearest.assign(cells, std::numeric_limits<float>::infinity());
  frame.point.assign(cells * 3, 0.0F);
  frame.color.assign(cells * 3, tsdf::kNoColor);
  frame.voxel_size = static_cast<float>(options_.voxel_size), frame.truncation = static_cast<float>(options_.truncation), frame.max_weight = static_cast<float>(options_.max_weight);
  frame.depth_noise = static_cast<float>(options_.depth_noise);
  frame.clear_only = clear_only;
  frame.occluded_clear = static_cast<float>(options_.occluded_clear);
  for (std::size_t at = 0; at < cells; ++at) {
    const auto& p = view.points[at];
    if (p[2] <= 0.0F) continue;
    frame.nearest[at] = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    const auto w = srf_engine::math::apply(map_from_camera, srf_engine::msgs::Vector3{p[0], p[1], p[2]});
    frame.point[at * 3] = static_cast<float>(w.x), frame.point[at * 3 + 1] = static_cast<float>(w.y), frame.point[at * 3 + 2] = static_cast<float>(w.z);
    if (const auto& c = view.colors[at]; (c[0] | c[1] | c[2]) != 0)  // 0 0 0 = 색을 모르는 점 (pointcloud.allow_no_texture_points)
      for (std::size_t k = 0; k < 3; ++k) frame.color[at * 3 + k] = static_cast<float>(c[k]);
  }
  judge(frame, map_from_camera.translation);
  const auto camera_from_map = srf_engine::math::inverse(map_from_camera);
  for (int col = 0; col < 3; ++col) {
    const auto axis = srf_engine::math::rotate(camera_from_map.rotation, {col == 0 ? 1.0 : 0.0, col == 1 ? 1.0 : 0.0, col == 2 ? 1.0 : 0.0});
    frame.camera_from_map[col] = static_cast<float>(axis.x), frame.camera_from_map[4 + col] = static_cast<float>(axis.y),
    frame.camera_from_map[8 + col] = static_cast<float>(axis.z);
  }
  frame.camera_from_map[3] = static_cast<float>(camera_from_map.translation.x);
  frame.camera_from_map[7] = static_cast<float>(camera_from_map.translation.y);
  frame.camera_from_map[11] = static_cast<float>(camera_from_map.translation.z);
  return frame;
}

void TsdfMap::carve(const TsdfView& view, const srf_engine::msgs::Transform& map_from_camera) {
  if (space_ && !view.points.empty()) space_->carve(frame_of(view, map_from_camera, false), map_from_camera.translation, options_.max_range, options_.max_range);
}

std::shared_ptr<const FreeSpace> TsdfMap::free_space() const { return space_ ? std::make_shared<const FreeSpace>(*space_) : nullptr; }

void TsdfMap::integrate(const TsdfView& view, const srf_engine::msgs::Transform& map_from_camera, double stamp, bool clear_only) {
  const double size = options_.voxel_size, trunc = options_.truncation, range_max = clear_only ? 0.0 : options_.max_range;
  const double range_clear = std::max(options_.max_range, options_.clear_range);  // range_max 를 넘는 것은 표면을 만들지 않는다
  if (!fault_.empty() && !on_cpu()) move_to_cpu({});  // 지난 장 뒤에 표면 · 칸을 못 읽었다
  std::vector<int> fresh;
  bool decayed = false;
  for (int attempt = 0; attempt < 2; ++attempt) try {  // 장치가 실패하면 cpu 로 옮겨 이 장을 한 번 더
    // shortcut: 커널이 돈 뒤 (빈 블록을 읽다가) 실패하면 이 장이 두 번 들어간다. 가중치 한 장 몫이라 둔다
    fresh.clear();
    if (!clear_only && options_.decay_half_life > 0.0 && last_stamp_ >= 0.0 && stamp > last_stamp_ && capacity_ > 0) {
      backend_->decay(static_cast<float>(std::pow(0.5, (stamp - last_stamp_) / options_.decay_half_life)), capacity_);
      decayed = true;
    }
    last_stamp_ = stamp;
    if (view.points.empty()) return;  // 쓸 측정이 없다: 아무것도 바꾸지 않는다

    // 1) 그 자세의 측정 (map 좌표)
    const std::size_t cells = view.points.size();
    const double step = view.step, umin = view.u0, umax = umin + view.cols * step, vmin = view.v0, vmax = vmin + view.rows * step;
    const tsdf::TsdfFrame frame = frame_of(view, map_from_camera, clear_only);
    const auto camera_from_map = srf_engine::math::inverse(map_from_camera);

    // 2) 측정점마다 광선을 따라 표면 앞뒤 truncation 의 블록을 만든다 (표면 둘레에만 칸이 생긴다)
    const double block = size * tsdf::kBlock;
    const auto origin = map_from_camera.translation;
    if (space_ && !clear_only) space_->carve(frame, origin, range_max, range_max);  // 먼 측정으로 먼 칸까지 비우면 (8 m) 거리 치우침이 바닥 밑을 파냈다 (2026-12-23 실물 182236)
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
    ++revision_;
    if (decayed)
      for (const auto& [key, slot] : blocks_) changed_[key] = revision_;  // 모든 칸의 가중치가 줄었다
    else
      for (const auto key : keys) changed_[key] = revision_;
    for (std::size_t i = 0; i < keys.size() && i < empty.size(); ++i) {
      if (empty[i] == 0) continue;  // 남은 칸이 없는 블록은 지도에서 뺀다
      blocks_.erase(keys[i]);
      free_slots_.push_back(slots[i]);
    }
    return;
  } catch (const std::exception& error) {
    fault_ = backend_name_ + ": " + error.what();
    move_to_cpu(fresh);
  }
}

void TsdfMap::clear_outside_radius(const srf_engine::msgs::Vector3& center, double radius) {
  const double block = options_.voxel_size * tsdf::kBlock;
  ++revision_;
  std::erase_if(blocks_, [&](const auto& entry) {
    const auto& b = slot_blocks_[static_cast<std::size_t>(entry.second)];
    if (std::hypot((b[0] + 0.5) * block - center.x, (b[1] + 0.5) * block - center.y, (b[2] + 0.5) * block - center.z) <= radius) return false;
    changed_[entry.first] = revision_;
    free_slots_.push_back(entry.second);
    return true;
  });
  if (space_) space_->clear_outside_radius(center, radius);
}

std::vector<TsdfMap::Block> TsdfMap::changed_since(std::uint64_t revision) const {
  std::vector<Block> out;
  for (const auto& [key, at] : changed_)
    if (at > revision) out.push_back(block_of(key));
  return out;
}

std::vector<int> TsdfMap::slots_of(const std::vector<Block>& blocks) const {
  std::vector<int> slots;
  for (const auto& b : blocks)
    if (const auto found = blocks_.find(key_of(b[0], b[1], b[2])); found != blocks_.end()) slots.push_back(found->second);
  std::sort(slots.begin(), slots.end());  // 장치에서 이어진 것끼리 읽게
  return slots;
}

std::vector<std::array<int, 3>> dilate(const std::vector<std::array<int, 3>>& blocks, int rings) {
  std::unordered_set<std::uint64_t> seen;
  std::vector<std::array<int, 3>> out;
  for (const auto& b : blocks)
    for (int z = -rings; z <= rings; ++z)
      for (int y = -rings; y <= rings; ++y)
        for (int x = -rings; x <= rings; ++x)
          if (seen.insert(key_of(b[0] + x, b[1] + y, b[2] + z)).second) out.push_back({b[0] + x, b[1] + y, b[2] + z});
  return out;
}

TsdfSurface TsdfMap::surface() const {
  std::vector<int> slots;
  slots.reserve(blocks_.size());
  for (const auto& [key, slot] : blocks_) slots.push_back(slot);
  return surface_of(slots);
}

TsdfSurface TsdfMap::surface(const std::vector<Block>& blocks) const { return surface_of(slots_of(blocks)); }

TsdfSurface TsdfMap::surface_of(const std::vector<int>& slots) const {
  std::vector<std::array<int, 3>> indices;
  indices.reserve(slots.size());
  for (const int slot : slots) indices.push_back(slot_blocks_[static_cast<std::size_t>(slot)]);
  try {
    return backend_->surface(slots, indices, static_cast<float>(options_.min_weight), static_cast<float>(options_.voxel_size));
  } catch (const std::exception& error) {
    fault_ = backend_name_ + ": " + error.what();
    auto voxels = voxels_of(slots);  // 결과 버퍼를 못 잡았을 수 있다: 칸을 읽어 cpu 로 뽑는다. 다음 장에 지도도 옮긴다
    std::vector<int> all(voxels.blocks.size());
    std::iota(all.begin(), all.end(), 0);
    return tsdf::make_cpu_backend(std::move(voxels.data))->surface(all, voxels.blocks, static_cast<float>(options_.min_weight), static_cast<float>(options_.voxel_size));
  }
}

TsdfMesh TsdfMap::mesh() const { return mesh(SurfaceNetsMesher{}); }

TsdfMesh TsdfMap::mesh(const SurfaceMesher& mesher) const { return mesher.extract(voxels()); }

TsdfMesh TsdfMap::closed_mesh(int smooth, double lambda, double mu) const {
  return space_ ? srf_point_cloud_reconstruction::closed_mesh(voxels(), *space_, smooth, lambda, mu) : TsdfMesh{};
}

TsdfVoxels TsdfMap::voxels() const {
  std::vector<int> slots;
  slots.reserve(blocks_.size());
  for (const auto& [key, slot] : blocks_) slots.push_back(slot);
  std::sort(slots.begin(), slots.end());
  return voxels_of(slots);
}

TsdfVoxels TsdfMap::voxels(const std::vector<Block>& blocks) const { return voxels_of(slots_of(blocks)); }

TsdfVoxels TsdfMap::voxels_of(const std::vector<int>& slots) const {
  static_assert(TsdfVoxels::kBlock == tsdf::kBlock && TsdfVoxels::kFloats == tsdf::kVoxelFloats, "TsdfVoxels 는 백엔드 칸 배치 그대로다");
  TsdfVoxels voxels;
  voxels.voxel_size = static_cast<float>(options_.voxel_size);
  voxels.min_weight = static_cast<float>(options_.min_weight);
  voxels.show_samples = tsdf::kShowSamples;
  voxels.blocks.reserve(slots.size());
  for (const int slot : slots) voxels.blocks.push_back(slot_blocks_[static_cast<std::size_t>(slot)]);
  try {
    backend_->read(slots, voxels.data);
  } catch (const std::exception& error) {
    if (fault_.empty()) fault_ = backend_name_ + ": " + error.what();
    lost_ = true;
    voxels.blocks.clear(), voxels.data.clear();
  }
  voxels.index();
  return voxels;
}

void TsdfMap::judge(tsdf::TsdfFrame& frame, const srf_engine::msgs::Vector3& camera) const {
  frame.weight.assign(frame.nearest.size(), 1.0F);
  if (options_.min_view_angle <= 0.0 && !options_.weight_by_range) return;
  using Point = std::array<float, 3>;
  const auto at = [&](int row, int col) { return static_cast<std::size_t>(row) * static_cast<std::size_t>(frame.cols) + static_cast<std::size_t>(col); };
  const auto dot = [](const Point& a, const Point& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  const float steep = static_cast<float>(std::cos(options_.min_view_angle));  // 이웃을 잇는 선과 광선의 |cos| 이 이보다 크면 광선을 따라 늘어섰다
  std::vector<std::size_t> dropped;
  for (int row = 0; row < frame.rows; ++row)
    for (int col = 0; col < frame.cols; ++col) {
      const std::size_t here = at(row, col);
      const float range = frame.nearest[here];
      if (!std::isfinite(range)) continue;
      const Point p{frame.point[here * 3], frame.point[here * 3 + 1], frame.point[here * 3 + 2]};
      const Point ray{(p[0] - static_cast<float>(camera.x)) / range, (p[1] - static_cast<float>(camera.y)) / range, (p[2] - static_cast<float>(camera.z)) / range};
      std::array<Point, 2> along{};  // 가로 · 세로로 면을 따라가는 방향 (두 이웃 가운데 덜 늘어선 쪽)
      bool flying = false, flat = true;
      for (std::size_t axis = 0; axis < 2; ++axis) {
        float best = 2.0F;
        int seen = 0;
        for (const int side : {-1, 1}) {
          const int r = row + (axis == 1 ? side : 0), c = col + (axis == 0 ? side : 0);
          if (r < 0 || c < 0 || r >= frame.rows || c >= frame.cols || !std::isfinite(frame.nearest[at(r, c)])) continue;
          const std::size_t next = at(r, c) * 3;
          Point d{(frame.point[next] - p[0]) * static_cast<float>(side), (frame.point[next + 1] - p[1]) * static_cast<float>(side), (frame.point[next + 2] - p[2]) * static_cast<float>(side)};
          const float length = std::sqrt(dot(d, d));
          if (length <= 0.0F) continue;
          for (auto& v : d) v /= length;
          ++seen;
          if (const float slope = std::abs(dot(d, ray)); slope < best) best = slope, along[axis] = d;
        }
        if (seen == 0) flat = false;
        else flying = flying || best > steep;  // 양쪽 이웃이 다 (한쪽이 비었으면 남은 쪽이) 광선을 따라 늘어섰다
      }
      if (options_.min_view_angle > 0.0 && flying) {
        dropped.push_back(here);
        continue;
      }
      if (!options_.weight_by_range) continue;
      float facing = 0.2F;  // 이웃이 없어 각을 모르는 점은 약하게
      if (flat) {
        const Point n{along[0][1] * along[1][2] - along[0][2] * along[1][1], along[0][2] * along[1][0] - along[0][0] * along[1][2], along[0][0] * along[1][1] - along[0][1] * along[1][0]};
        if (const float length = std::sqrt(dot(n, n)); length > 1e-6F) facing = std::max(0.1F, std::abs(dot(n, ray)) / length);
      }
      frame.weight[here] = facing / std::max(1.0F, range * range);
    }
  for (const std::size_t here : dropped) frame.nearest[here] = std::numeric_limits<float>::infinity();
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
