// floor_correction: 3° 기울고 4 cm 뜬 바닥 (벽 점 섞임) 을 z = 0 · 수평으로 되돌리고, 바닥이 없으면 고치지 않는다
#include <array>
#include <cmath>
#include <vector>

#include "srf_engine/math.hpp"
#include "srf_point_cloud_reconstruction/floor_fit.hpp"
#include "test_framework.hpp"

using namespace srf_point_cloud_reconstruction;

SRF_TEST(floor_fit_levels_tilted_floor) {
  srf_engine::msgs::Transform map_from_camera;  // 회전 없음, 카메라는 (0, 0, 0.25)
  map_from_camera.translation = {0.0, 0.0, 0.25};
  const double tilt = std::tan(3.0 * M_PI / 180.0);
  std::vector<std::array<float, 3>> pts;  // 카메라 좌표 (= 지도 - 0.25 z)
  for (double x = 0.3; x <= 2.0; x += 0.02)
    for (double y = -0.8; y <= 0.8; y += 0.02) pts.push_back({float(x), float(y), float(0.04 + tilt * x - 0.25)});
  for (double y = -0.8; y <= 0.8; y += 0.02)
    for (double z = 0.0; z <= 0.3; z += 0.02) pts.push_back({2.2F, float(y), float(z - 0.25)});  // 벽
  const auto c = floor_correction(pts, map_from_camera);
  CHECK(c.has_value());
  if (!c) return;
  const auto fixed = srf_engine::math::compose(*c, map_from_camera);
  double worst = 0.0;
  for (double x = 0.3; x <= 2.0; x += 0.1) {
    const auto m = srf_engine::math::apply(fixed, srf_engine::msgs::Vector3{x, 0.3, 0.04 + tilt * x - 0.25});
    worst = std::max(worst, std::abs(m.z));
  }
  CHECK(worst < 0.004);
  CHECK(!floor_correction({{0.0F, 0.0F, 1.0F}}, map_from_camera).has_value());
}
