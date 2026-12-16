#pragma once

#include <array>
#include <optional>
#include <vector>

#include "srf_engine/msgs.hpp"

namespace srf_point_cloud_reconstruction {

// 장마다 바닥 맞추기: 실기 카메라 자세는 몇 도 기울어 (1 m 앞 바닥 +3 cm, 2.7 m 앞 +11 cm) 같은 바닥이 보는 자리마다 다른 높이로 쌓여
// 두 겹 (위 겹이 물체로 잡힌다) 이 된다. 지도 z 0 근처 점에서 바닥 평면을 찾아 (RANSAC + 최소제곱) 그 평면을 z = 0 · 수평으로 옮기는 보정을 낸다.
struct FloorFitOptions {
  double band = 0.15;          // 지도 z 가 이 안인 점만 바닥 후보 (m)
  double max_range = 2.5;      // 카메라에서 이 거리 안 점만 (m)
  double inlier = 0.015;       // 평면에서 이 거리 안이면 바닥 (m)
  double max_tilt_deg = 6.0;   // 보정 기울기 한도 — 넘으면 바닥이 아닌 것 (벽 · 경사) 으로 보고 안 고친다
  double max_shift = 0.12;     // 카메라 아래 바닥 높이 보정 한도 (m)
  int min_inliers = 400;
  int iterations = 80;
};

// map_from_camera 로 지도에 놓은 camera_points 의 바닥이 z = 0 · 수평이 되게 하는 보정 C (지도 → 지도).
// 고친 자세 = compose(C, map_from_camera). 바닥을 못 찾으면 nullopt.
std::optional<srf_engine::msgs::Transform> floor_correction(const std::vector<std::array<float, 3>>& camera_points,
                                                            const srf_engine::msgs::Transform& map_from_camera,
                                                            const FloorFitOptions& options = {});

}  // namespace srf_point_cloud_reconstruction
