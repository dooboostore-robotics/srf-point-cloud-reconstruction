#pragma once

// 바닥 위 물체의 3D 상자 — TSDF 표면 점에서 바로 (로봇 검출기 결과가 아니라 다시 만든 세계에서).
//   바닥보다 min_height 넘게 뜬 점 → 2 cm 칸으로 이어진 덩어리 → 덩어리마다 바닥에서 본 주축 방향 상자.
//   바닥 높이는 map z = 0 이 아니라 그 자리에서 다시 만든 바닥 (floor_cell 칸마다 z = 0 ± floor_band 안 점의 5 백분위 — 가장 낮은 쪽) — 위치 추정 · depth 가
//   바닥을 1 ~ 2 cm 띄우거나 꺼뜨리면 바닥 자체가 물체로 잡혔다 (10 × 8 × 2 cm, 사용자 2026-12-15). 바닥 점이 없는 칸은 이웃 칸, 그것도 없으면 0
//   한 변이 max_size 를 넘는 덩어리 (벽 · 큰 장애물) 와 점이 min_points 보다 적은 덩어리 (잡음) 는 뺀다.
//   2D 지도에서 막힌 칸 (벽 · 아는 장애물, 둘레를 넓혀서) 에 떨어진 점은 처음부터 보지 않는다 — 지도에 없는 것만 물체다.
// 순수 계산: 노드 · 스레드 없음.
#include <array>
#include <cstdint>
#include <vector>

#include "srf_engine/msgs.hpp"

namespace srf_point_cloud_reconstruction {

struct ObjectBox {
  double x = 0.0, y = 0.0;              // 바닥 위 중심 (map)
  double yaw = 0.0;                     // 긴 변 방향 (rad)
  double length = 0.0, width = 0.0;     // 긴 변 · 짧은 변 (m)
  double z_min = 0.0, z_max = 0.0;      // 높이 범위 (m)
  std::size_t points = 0;
  // 세워졌다: 높이가 바닥에서 본 긴 변보다 길다 (선 캔 · 세운 병). 장축이 위아래다
  [[nodiscard]] bool standing() const { return z_max - z_min > length; }
};

struct ObjectBoxOptions {
  double min_height = 0.015;  // m — 바닥 잡음 · 바닥 두께 위
  double max_height = 0.6;    // m — 이보다 위의 점은 보지 않는다
  double cell = 0.02;         // m — 이 칸끼리 맞닿으면 한 덩어리
  double max_size = 0.6;      // m — 이보다 긴 덩어리는 물체가 아니다 (벽)
  std::size_t min_points = 20;
  double floor_cell = 0.20;   // m — 바닥 높이를 따로 재는 칸
  double floor_band = 0.05;   // m — 이 안 (z = 0 ± band) 의 점으로 바닥을 잰다
  std::size_t floor_min_points = 20;  // 칸에 바닥 점이 이만큼은 있어야 그 칸 바닥을 믿는다
};

// 2D 지도의 막힌 칸 (점유 65 이상) 을 margin 만큼 넓힌 것 — 위치 추정 오차 · 벽 두께. 지도 원점이 돌아가 있으면 그 각도까지
class MapMask {
 public:
  MapMask() = default;
  MapMask(const srf_engine::msgs::OccupancyGrid& map, double margin);
  [[nodiscard]] bool blocked(double x, double y) const;
  [[nodiscard]] bool empty() const { return blocked_.empty(); }

 private:
  double ox_ = 0.0, oy_ = 0.0, cos_ = 1.0, sin_ = 0.0, resolution_ = 0.05;
  int width_ = 0, height_ = 0;
  std::vector<std::uint8_t> blocked_;
};

// 바닥을 어떻게 봤는지 (화면에 바닥 면으로): floor_cell 칸마다 잰 바닥 높이. 바닥 점이 모자란 칸은 없다 (이웃 칸 · 0 으로 채워 쓴다)
struct FloorCell {
  double x = 0.0, y = 0.0;  // 칸 가운데 (map)
  double z = 0.0;           // 그 칸 바닥 높이 (map)
  std::size_t points = 0;   // 잰 점 수
};
struct FloorInfo {
  double cell = 0.0;  // 칸 한 변 (m) = ObjectBoxOptions::floor_cell
  std::vector<FloorCell> cells;
  double highest = 0.0, lowest = 0.0;  // 잰 칸 바닥 중 가장 높은 · 낮은 것 (m)
};

std::vector<ObjectBox> find_object_boxes(const std::vector<std::array<float, 3>>& points, const ObjectBoxOptions& options = {},
                                         const MapMask* mask = nullptr, FloorInfo* floor = nullptr);

// 3D 마커 꼴 (MapMarker · ROS Marker 의 pose + scale): 상자 가운데 (z 는 높이 중간) 에, 방향은 축의 길이 순서로 —
//   local x = 장축 (길이 · 폭 · 높이 중 가장 긴 쪽: 세워진 것은 위아래), local y = 가운데 축, local z = 짧은 축.
//   scale 도 같은 순서 (x = 장축 길이 ≥ y ≥ z = 짧은 축 길이). 장축 방향 = rotate(orientation, (1, 0, 0))
void box_pose(const ObjectBox& box, srf_engine::msgs::Pose& pose, srf_engine::msgs::Vector3& scale);

}  // namespace srf_point_cloud_reconstruction
