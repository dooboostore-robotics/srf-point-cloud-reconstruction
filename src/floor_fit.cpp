#include "srf_point_cloud_reconstruction/floor_fit.hpp"

#include <cmath>
#include <cstdint>

#include "srf_engine/math.hpp"

namespace srf_point_cloud_reconstruction {

std::optional<srf_engine::msgs::Transform> floor_correction(const std::vector<std::array<float, 3>>& camera_points,
                                                            const srf_engine::msgs::Transform& map_from_camera,
                                                            const FloorFitOptions& o) {
  std::vector<std::array<double, 3>> q;  // 지도 위 바닥 후보
  const std::size_t step = camera_points.size() > 20000 ? camera_points.size() / 20000 : 1;
  for (std::size_t i = 0; i < camera_points.size(); i += step) {
    const auto& p = camera_points[i];
    if (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] > o.max_range * o.max_range) continue;
    const auto m = srf_engine::math::apply(map_from_camera, srf_engine::msgs::Vector3{p[0], p[1], p[2]});
    if (std::abs(m.z) <= o.band) q.push_back({m.x, m.y, m.z});
  }
  if (static_cast<int>(q.size()) < o.min_inliers) return std::nullopt;
  const double min_nz = std::cos(o.max_tilt_deg * M_PI / 180.0);
  std::uint32_t seed = 12345;
  const auto pick = [&] { seed = seed * 1664525U + 1013904223U; return q[(seed >> 8) % q.size()]; };
  std::array<double, 4> best{0, 0, 1, 0};  // n · x + d = 0
  int best_count = 0;
  for (int it = 0; it < o.iterations; ++it) {
    const auto a = pick(), b = pick(), c = pick();
    const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len < 1e-9) continue;
    nx /= len, ny /= len, nz /= len;
    if (nz < 0) nx = -nx, ny = -ny, nz = -nz;
    if (nz < min_nz) continue;
    const double d = -(nx * a[0] + ny * a[1] + nz * a[2]);
    int count = 0;
    for (const auto& p : q) count += std::abs(nx * p[0] + ny * p[1] + nz * p[2] + d) < o.inlier;
    if (count > best_count) best_count = count, best = {nx, ny, nz, d};
  }
  if (best_count < o.min_inliers) return std::nullopt;
  // 다듬기: 바닥 점으로 z = a x + b y + c 최소제곱
  double sxx = 0, sxy = 0, sx = 0, syy = 0, sy = 0, n = 0, sxz = 0, syz = 0, sz = 0;
  for (const auto& p : q) {
    if (std::abs(best[0] * p[0] + best[1] * p[1] + best[2] * p[2] + best[3]) >= o.inlier) continue;
    sxx += p[0] * p[0], sxy += p[0] * p[1], sx += p[0], syy += p[1] * p[1], sy += p[1], n += 1, sxz += p[0] * p[2], syz += p[1] * p[2], sz += p[2];
  }
  const double m[3][3] = {{sxx, sxy, sx}, {sxy, syy, sy}, {sx, sy, n}};
  const double r[3] = {sxz, syz, sz};
  const auto det3 = [](const double k[3][3]) {
    return k[0][0] * (k[1][1] * k[2][2] - k[1][2] * k[2][1]) - k[0][1] * (k[1][0] * k[2][2] - k[1][2] * k[2][0]) +
           k[0][2] * (k[1][0] * k[2][1] - k[1][1] * k[2][0]);
  };
  const double det = det3(m);
  if (std::abs(det) < 1e-12) return std::nullopt;
  double sol[3];
  for (int col = 0; col < 3; ++col) {  // 크라머
    double k[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) k[i][j] = j == col ? r[i] : m[i][j];
    sol[col] = det3(k) / det;
  }
  const double pa = sol[0], pb = sol[1], pc = sol[2];
  const double norm = std::sqrt(pa * pa + pb * pb + 1.0);
  const double nx = -pa / norm, ny = -pb / norm, nz = 1.0 / norm;
  if (nz < min_nz) return std::nullopt;
  const double cx = map_from_camera.translation.x, cy = map_from_camera.translation.y;
  const double cz = pa * cx + pb * cy + pc;  // 카메라 아래 바닥 높이
  if (std::abs(cz) > o.max_shift) return std::nullopt;
  // n 을 +z 로 돌리는 회전 (축 n × z, 각 acos(nz)), 카메라 아래 바닥점 p0 를 축으로 돌리고 z = 0 으로 내린다
  srf_engine::msgs::Transform rot;
  const double ax = ny, ay = -nx, alen = std::sqrt(ax * ax + ay * ay);
  const double angle = std::acos(std::min(1.0, nz));
  if (alen > 1e-12) {
    const double s = std::sin(angle / 2.0) / alen;
    rot.rotation = {ax * s, ay * s, 0.0, std::cos(angle / 2.0)};
  }
  const auto rp0 = srf_engine::math::apply(rot, srf_engine::msgs::Vector3{cx, cy, cz});
  srf_engine::msgs::Transform out = rot;
  out.translation = {cx - rp0.x, cy - rp0.y, -rp0.z};
  return out;
}

}  // namespace srf_point_cloud_reconstruction
