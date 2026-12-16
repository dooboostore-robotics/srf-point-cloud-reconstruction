#include "srf_point_cloud_reconstruction/object_boxes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

#include "srf_engine/math.hpp"

namespace srf_point_cloud_reconstruction {
namespace {

std::uint64_t cell_key(std::int64_t x, std::int64_t y, std::int64_t z) {
  constexpr std::int64_t kBias = 1 << 20, kMask = (1 << 21) - 1;
  return (static_cast<std::uint64_t>((x + kBias) & kMask) << 42) | (static_cast<std::uint64_t>((y + kBias) & kMask) << 21) |
         static_cast<std::uint64_t>((z + kBias) & kMask);
}

}  // namespace

MapMask::MapMask(const srf_engine::msgs::OccupancyGrid& map, double margin)
    : ox_(map.info.origin.position.x), oy_(map.info.origin.position.y), resolution_(map.info.resolution),
      width_(static_cast<int>(map.info.width)), height_(static_cast<int>(map.info.height)) {
  const auto& q = map.info.origin.orientation;
  const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  cos_ = std::cos(yaw), sin_ = std::sin(yaw);
  if (width_ <= 0 || height_ <= 0 || map.data.size() < static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_)) {
    width_ = height_ = 0;
    return;
  }
  blocked_.assign(static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_), 0);
  const int grow = static_cast<int>(std::ceil(margin / resolution_));
  for (int y = 0; y < height_; ++y)
    for (int x = 0; x < width_; ++x) {
      if (map.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width_) + static_cast<std::size_t>(x)] < 65) continue;
      for (int dy = -grow; dy <= grow; ++dy)
        for (int dx = -grow; dx <= grow; ++dx) {
          const int nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= width_ || ny >= height_ || dx * dx + dy * dy > grow * grow) continue;
          blocked_[static_cast<std::size_t>(ny) * static_cast<std::size_t>(width_) + static_cast<std::size_t>(nx)] = 1;
        }
    }
}

bool MapMask::blocked(double x, double y) const {
  if (blocked_.empty()) return false;
  const double dx = x - ox_, dy = y - oy_;
  const int gx = static_cast<int>(std::floor((cos_ * dx + sin_ * dy) / resolution_));
  const int gy = static_cast<int>(std::floor((-sin_ * dx + cos_ * dy) / resolution_));
  if (gx < 0 || gy < 0 || gx >= width_ || gy >= height_) return false;  // 지도 밖: 모른다 (물체일 수 있다)
  return blocked_[static_cast<std::size_t>(gy) * static_cast<std::size_t>(width_) + static_cast<std::size_t>(gx)] != 0;
}

std::vector<ObjectBox> find_object_boxes(const std::vector<std::array<float, 3>>& points, const ObjectBoxOptions& options,
                                         const MapMask* mask, FloorInfo* floor) {
  // 0) 그 자리 바닥 높이: floor_cell 칸마다 z = 0 ± floor_band 안 점의 5 백분위 — 물체는 바닥 위에 놓이니 가장 낮은 점들이 바닥이다.
  //   25 백분위였을 때는 로봇이 다가가 바닥이 몸에 가리면 그 칸에 물체 옆면 점만 남아 바닥이 4 ~ 5 cm 로 잡혀
  //   누운 캔 (5 cm) 이 1 cm 짜리로 깎여 사라졌다 (lock on 이 풀렸다, 사용자 2026-12-16)
  const auto floor_index = [&](double v) { return static_cast<std::int64_t>(std::floor(v / options.floor_cell)); };
  std::unordered_map<std::uint64_t, std::vector<float>> floor_samples;
  for (const auto& p : points)
    if (std::abs(p[2]) <= options.floor_band) floor_samples[cell_key(floor_index(p[0]), floor_index(p[1]), 0)].push_back(p[2]);
  std::unordered_map<std::uint64_t, double> floor_z;
  if (floor != nullptr) *floor = FloorInfo{options.floor_cell, {}, 0.0, 0.0};
  for (auto& [key, zs] : floor_samples) {
    if (zs.size() < options.floor_min_points) continue;
    auto at = zs.begin() + static_cast<std::ptrdiff_t>(zs.size() / 20);
    std::nth_element(zs.begin(), at, zs.end());
    floor_z[key] = *at;
  }
  if (floor != nullptr) {
    for (const auto& p : points) {  // 칸 가운데는 칸 번호에서 — 키에서 되돌리지 않고 점 하나로 칸마다 한 번
      const auto key = cell_key(floor_index(p[0]), floor_index(p[1]), 0);
      const auto it = floor_z.find(key);
      if (it == floor_z.end() || std::abs(p[2]) > options.floor_band) continue;
      const auto samples = floor_samples.find(key);
      if (samples->second.empty()) continue;  // 이미 넣은 칸
      floor->cells.push_back({(static_cast<double>(floor_index(p[0])) + 0.5) * options.floor_cell,
                              (static_cast<double>(floor_index(p[1])) + 0.5) * options.floor_cell, it->second, samples->second.size()});
      floor->highest = std::max(floor->highest, it->second), floor->lowest = std::min(floor->lowest, it->second);
      samples->second.clear();
    }
  }
  const auto floor_at = [&](double x, double y) {
    const auto gx = floor_index(x), gy = floor_index(y);
    if (const auto it = floor_z.find(cell_key(gx, gy, 0)); it != floor_z.end()) return it->second;
    double sum = 0.0;
    int n = 0;
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        if (const auto it = floor_z.find(cell_key(gx + dx, gy + dy, 0)); it != floor_z.end()) sum += it->second, ++n;
    return n > 0 ? sum / n : 0.0;
  };
  std::vector<float> height(points.size());  // 그 자리 바닥에서 잰 높이
  for (std::size_t i = 0; i < points.size(); ++i) height[i] = static_cast<float>(points[i][2] - floor_at(points[i][0], points[i][1]));
  // 1) 바닥 위 점을 칸으로 (칸 → 그 칸의 점 번호들). 지도에 이미 있는 자리 (벽 · 아는 장애물 + 여유) 의 점은 "막힌" 칸 —
  //   덩어리를 시작하지 못하고, 밖에서 시작한 덩어리가 그 자리 기둥의 맨 위 칸일 때만 붙인다 (아래 2).
  //   벽 둘레 점을 그냥 버리면 벽에 붙어 누운 캔이 지도 칸 (5 cm) + 여유 (5 cm) 만큼 깎여 12 cm 가 6 cm 로 나왔다 (사용자 2026-12-16)
  struct Cell {
    std::array<std::int64_t, 3> index;
    std::vector<std::size_t> members;
    int component = -1;
    bool open = false;  // 지도에 없는 자리의 점이 하나라도 있다
  };
  std::unordered_map<std::uint64_t, std::size_t> lookup;
  std::unordered_map<std::uint64_t, std::int64_t> column_top;  // 바닥 칸 기둥 (x, y) 마다 가장 높은 칸 (z 번호) — 벽 면은 위로 이어진다
  std::vector<Cell> cells;
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto& p = points[i];
    if (height[i] < options.min_height || height[i] > options.max_height) continue;
    const bool blocked = mask != nullptr && mask->blocked(p[0], p[1]);
    const std::array<std::int64_t, 3> index{static_cast<std::int64_t>(std::floor(p[0] / options.cell)),
                                            static_cast<std::int64_t>(std::floor(p[1] / options.cell)),
                                            static_cast<std::int64_t>(std::floor(height[i] / options.cell))};
    const auto [it, fresh] = lookup.try_emplace(cell_key(index[0], index[1], index[2]), cells.size());
    if (fresh) cells.push_back({index, {}, -1, false});
    cells[it->second].members.push_back(i);
    if (!blocked) cells[it->second].open = true;
    auto [top, first] = column_top.try_emplace(cell_key(index[0], index[1], 0), index[2]);
    if (!first) top->second = std::max(top->second, index[2]);
  }
  // 막힌 칸은 그 기둥의 맨 위 (한 칸 여유) 일 때만 덩어리에 든다 — 벽에 붙은 물체 윗면은 들고, 벽 면 (더 위로 이어짐) 은 안 든다
  const auto joins = [&](const Cell& cell) { return cell.open || column_top[cell_key(cell.index[0], cell.index[1], 0)] <= cell.index[2] + 1; };
  // 2) 맞닿은 칸 (26 이웃) 끼리 한 덩어리
  std::vector<ObjectBox> boxes;
  std::vector<std::size_t> stack, members;
  for (std::size_t start = 0; start < cells.size(); ++start) {
    if (cells[start].component >= 0 || !cells[start].open) continue;  // 막힌 칸에서는 시작하지 않는다 (지도에 있는 것)
    const int component = static_cast<int>(start);
    cells[start].component = component;
    stack.assign(1, start);
    members.clear();
    while (!stack.empty()) {
      const Cell& cell = cells[stack.back()];
      stack.pop_back();
      members.insert(members.end(), cell.members.begin(), cell.members.end());
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dz = -1; dz <= 1; ++dz) {
            const auto found = lookup.find(cell_key(cell.index[0] + dx, cell.index[1] + dy, cell.index[2] + dz));
            if (found == lookup.end() || cells[found->second].component >= 0 || !joins(cells[found->second])) continue;
            cells[found->second].component = component;
            stack.push_back(found->second);
          }
    }
    if (members.size() < options.min_points) continue;
    // 3) 바닥에서 본 주축 (xy 공분산의 큰 고유벡터) 방향으로 상자
    double mx = 0, my = 0;
    for (const std::size_t i : members) mx += points[i][0], my += points[i][1];
    mx /= static_cast<double>(members.size()), my /= static_cast<double>(members.size());
    double sxx = 0, syy = 0, sxy = 0;
    for (const std::size_t i : members) {
      const double dx = points[i][0] - mx, dy = points[i][1] - my;
      sxx += dx * dx, syy += dy * dy, sxy += dx * dy;
    }
    const double yaw = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
    const double c = std::cos(yaw), s = std::sin(yaw);
    double a_min = 1e9, a_max = -1e9, b_min = 1e9, b_max = -1e9, h_min = 1e9, z_max = -1e9;
    for (const std::size_t i : members) {
      const double dx = points[i][0] - mx, dy = points[i][1] - my;
      const double a = c * dx + s * dy, b = -s * dx + c * dy;
      a_min = std::min(a_min, a), a_max = std::max(a_max, a), b_min = std::min(b_min, b), b_max = std::max(b_max, b);
      h_min = std::min(h_min, static_cast<double>(height[i])), z_max = std::max(z_max, static_cast<double>(points[i][2]));
    }
    ObjectBox box;
    box.length = a_max - a_min, box.width = b_max - b_min;
    if (box.length > options.max_size || box.width > options.max_size) continue;  // 벽 · 큰 장애물
    const double ca = 0.5 * (a_min + a_max), cb = 0.5 * (b_min + b_max);
    box.x = mx + c * ca - s * cb, box.y = my + s * ca + c * cb;
    box.yaw = yaw;
    const double floor = floor_at(box.x, box.y);
    box.z_min = floor + (h_min < 2.0 * options.min_height ? 0.0 : h_min);  // 바닥에 닿았으면 (그 자리) 바닥부터 — map 높이
    box.z_max = z_max;
    box.points = members.size();
    boxes.push_back(box);
  }
  return boxes;
}

void box_pose(const ObjectBox& box, srf_engine::msgs::Pose& pose, srf_engine::msgs::Vector3& scale) {
  const double height = box.z_max - box.z_min;
  pose.position = {box.x, box.y, 0.5 * (box.z_min + box.z_max)};
  // from_yaw(yaw) 의 축 = (바닥 긴 변 u, 바닥 짧은 변 v, 위 z). 거기서 길이 순서대로 돌린다 (오른손 좌표 유지)
  srf_engine::msgs::Quaternion turn{0.0, 0.0, 0.0, 1.0};
  if (box.standing()) {  // 위 > 바닥 긴 변 ≥ 바닥 짧은 변: x→z · y→u · z→v ((1,1,1) 둘레 −120°)
    turn = srf_engine::math::from_axis_angle({1.0, 1.0, 1.0}, -2.0 * M_PI / 3.0);
    scale = {height, box.length, box.width};
  } else if (height > box.width) {  // 바닥 긴 변 ≥ 위 > 바닥 짧은 변: x→u · y→z · z→−v (x 둘레 +90°)
    turn = srf_engine::math::from_axis_angle({1.0, 0.0, 0.0}, M_PI / 2.0);
    scale = {box.length, height, box.width};
  } else {  // 납작한 것: 위가 가장 짧다
    scale = {box.length, box.width, height};
  }
  pose.orientation = srf_engine::math::multiply(srf_engine::math::from_yaw(box.yaw), turn);
}

}  // namespace srf_point_cloud_reconstruction
