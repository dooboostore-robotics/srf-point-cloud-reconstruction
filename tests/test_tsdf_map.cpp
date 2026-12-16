// TsdfMap: a box in front of a wall becomes surface, and disappears once the camera sees the wall through where it was
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "srf_engine/math.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace {

// Camera at the origin looking along +z (map = camera frame). Wall at z = 1 m; with the box, a 0.2 m square at z = 0.7 m hides its middle
std::vector<std::array<float, 3>> scene(bool box) {
  std::vector<std::array<float, 3>> points;
  for (double v = -0.3; v <= 0.3; v += 0.003)
    for (double u = -0.3; u <= 0.3; u += 0.003) {
      const double z = box && std::abs(u) < 0.14 && std::abs(v) < 0.14 ? 0.7 : 1.0;
      points.push_back({static_cast<float>(u * z), static_cast<float>(v * z), static_cast<float>(z)});
    }
  return points;
}

std::size_t near_points(const srf_point_cloud_reconstruction::TsdfSurface& surface) {  // surface points closer than the wall
  std::size_t n = 0;
  for (const auto& p : surface.positions) n += p[2] < 0.9F ? 1 : 0;
  return n;
}

}  // namespace

SRF_TEST(tsdf_map_forgets_a_removed_object) {
  srf_point_cloud_reconstruction::TsdfMap map;
  const srf_engine::msgs::Transform camera;  // identity
  for (int i = 0; i < 5; ++i) map.integrate(scene(true), {}, camera, i * 0.2);
  CHECK(near_points(map.surface()) > 100);  // the box face is there
  for (int i = 5; i < 20; ++i) map.integrate(scene(false), {}, camera, i * 0.2);
  CHECK_EQ(std::size_t{0}, near_points(map.surface()));  // seen through: gone
  CHECK(map.surface().positions.size() > 1000);          // the wall stays
}

SRF_TEST(tsdf_map_mesh_is_the_wall_facing_the_camera) {  // surface nets: triangles on the wall at z = 1, facing the camera (-z)
  srf_point_cloud_reconstruction::TsdfMap map;
  const srf_engine::msgs::Transform camera;
  std::vector<std::array<std::uint8_t, 3>> colors(scene(false).size(), std::array<std::uint8_t, 3>{200, 40, 40});
  for (int i = 0; i < 5; ++i) map.integrate(scene(false), colors, camera, i * 0.2);
  const auto mesh = map.mesh();
  CHECK(mesh.triangles.size() > 1000);
  CHECK_EQ(mesh.positions.size(), mesh.colors.size());
  double worst = 0.0, nz = 0.0;
  for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
    worst = std::max(worst, std::abs(mesh.positions[i][2] - 1.0));
    nz += mesh.normals[i][2];
  }
  CHECK(worst < 0.015);                                          // on the wall (within a voxel and a half)
  CHECK(nz / static_cast<double>(mesh.positions.size()) < -0.9);  // facing the camera
  CHECK(mesh.colors[0][0] > 150 && mesh.colors[0][1] < 90);        // the wall's red
  for (const auto& t : mesh.triangles) {  // front face (right hand) also faces the camera
    const auto& a = mesh.positions[t[0]];
    const auto& b = mesh.positions[t[1]];
    const auto& c = mesh.positions[t[2]];
    const double fz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (fz > 1e-9) {
      CHECK(fz <= 1e-9);
      break;
    }
  }
}

namespace {

// Camera 0.4 m up looking 45° down at the floor; optional box (6.6 x 6.6 x 12 cm) 0.4 m ahead. Points in the optical frame.
srf_engine::msgs::Transform oblique_camera() {
  const double c = std::sqrt(0.5);
  const double r[3][3] = {{0, -c, c}, {-1, 0, 0}, {0, -c, -c}};  // columns: optical x, y, z in the map
  const double w = std::sqrt(1 + r[0][0] + r[1][1] + r[2][2]) / 2;
  srf_engine::msgs::Transform t;
  t.translation = {0, 0, 0.4};
  t.rotation = {(r[2][1] - r[1][2]) / (4 * w), (r[0][2] - r[2][0]) / (4 * w), (r[1][0] - r[0][1]) / (4 * w), w};
  return t;
}

std::vector<std::array<float, 3>> floor_scene(bool box, const srf_engine::msgs::Transform& camera) {
  std::vector<std::array<float, 3>> points;
  for (double v = -0.4; v <= 0.4; v += 0.003)  // a D435 at 640 px is about 0.0031 per pixel
    for (double u = -0.5; u <= 0.5; u += 0.003) {
      const auto d = srf_engine::math::rotate(camera.rotation, {u, v, 1.0});
      if (d.z >= 0) continue;
      double best = -0.4 / d.z;
      if (box)
        for (double t = 0; t < best; t += 0.002) {
          const double x = d.x * t, y = d.y * t, z = 0.4 + d.z * t;
          if (x > 0.367 && x < 0.433 && std::abs(y) < 0.033 && z > 0 && z < 0.12) {
            best = t;
            break;
          }
        }
      if (best < 3) points.push_back({static_cast<float>(u * best), static_cast<float>(v * best), static_cast<float>(best)});
    }
  return points;
}

std::size_t above_floor(const srf_point_cloud_reconstruction::TsdfSurface& surface) {
  std::size_t n = 0;
  for (const auto& p : surface.positions) n += p[2] > 0.015F ? 1 : 0;
  return n;
}

}  // namespace

// Seen from above at an angle and the camera not moving: a removed box goes within a few frames (the free-space check
// found no measurement in its own direction cell and kept the box forever; its bottom layer kept its color)
SRF_TEST(tsdf_map_forgets_a_removed_object_seen_from_above) {
  srf_point_cloud_reconstruction::TsdfMap map;
  const auto camera = oblique_camera();
  for (int i = 0; i < 10; ++i) map.integrate(floor_scene(true, camera), {}, camera, i * 0.2);
  CHECK(above_floor(map.surface()) > 30);
  for (int i = 10; i < 16; ++i) map.integrate(floor_scene(false, camera), {}, camera, i * 0.2);
  CHECK(above_floor(map.surface()) <= 3);
}

// The map is built from the estimated pose, which jitters (±1 cm, ±0.5°): what is still there must stay
// (forgetting on half a voxel of "seen through" erased half the floor)
SRF_TEST(tsdf_map_keeps_surfaces_under_pose_jitter) {
  srf_point_cloud_reconstruction::TsdfMap map;
  const auto camera = oblique_camera();
  const auto points = floor_scene(true, camera);
  for (int i = 0; i < 10; ++i) map.integrate(points, {}, camera, i * 0.2);
  const std::size_t before = map.surface().positions.size();
  std::uint32_t seed = 3;
  const auto jitter = [&seed](double a) {
    seed = seed * 1664525U + 1013904223U;
    return (static_cast<double>(seed >> 8) / (1 << 24) * 2 - 1) * a;
  };
  for (int i = 10; i < 40; ++i) {
    auto estimated = camera;
    estimated.translation = {jitter(0.01), jitter(0.01), 0.4 + jitter(0.005)};
    estimated.rotation = srf_engine::math::multiply(srf_engine::math::from_yaw(jitter(0.0087)), camera.rotation);
    map.integrate(points, {}, estimated, i * 0.2);
  }
  CHECK(map.surface().positions.size() >= before * 9 / 10);
  CHECK(above_floor(map.surface()) > 30);
}

// The GPU (OpenCL) runs the same per-voxel formula as the CPU: same surface (within float rounding). Skipped without a GPU
SRF_TEST(tsdf_map_gpu_matches_cpu) {
  srf_point_cloud_reconstruction::TsdfOptions cpu_options, gpu_options;
  cpu_options.device = "cpu";
  gpu_options.device = "auto";
  srf_point_cloud_reconstruction::TsdfMap cpu(cpu_options), gpu(gpu_options);
  if (gpu.backend_name().rfind("cpu", 0) == 0) return;  // no GPU here
  const auto camera = oblique_camera();
  for (int i = 0; i < 6; ++i) {
    const auto points = floor_scene(i < 3, camera);
    cpu.integrate(points, {}, camera, i * 0.2);
    gpu.integrate(points, {}, camera, i * 0.2);
  }
  const auto a = cpu.surface().positions.size(), b = gpu.surface().positions.size();
  CHECK(a > 1000);
  CHECK(b + b / 50 >= a && a + a / 50 >= b);  // within 2 %
  CHECK_EQ(cpu.blocks(), gpu.blocks());
  const auto ma = cpu.mesh().triangles.size(), mb = gpu.mesh().triangles.size();  // the mesh reads the voxels back from the GPU
  CHECK(ma > 1000);
  CHECK(mb + mb / 50 >= ma && ma + ma / 50 >= mb);
}

namespace {

// Camera 0.3 m up at x, pitched down; floor points with D435-like noise (σ = 5 mm · z²), every second pixel of 640x360
srf_engine::msgs::Transform floor_camera(double x, double pitch_down) {
  const double c = std::cos(pitch_down), s = std::sin(pitch_down);
  const double r[3][3] = {{0, -s, c}, {-1, 0, 0}, {0, -c, -s}};
  const double w = std::sqrt(1 + r[0][0] + r[1][1] + r[2][2]) / 2;
  srf_engine::msgs::Transform t;
  t.translation = {x, 0, 0.3};
  t.rotation = {(r[2][1] - r[1][2]) / (4 * w), (r[0][2] - r[2][0]) / (4 * w), (r[1][0] - r[0][1]) / (4 * w), w};
  return t;
}

std::vector<std::array<float, 3>> noisy_floor(const srf_engine::msgs::Transform& camera, std::uint32_t& seed) {
  std::vector<std::array<float, 3>> points;
  const auto gauss = [&seed] {  // Box–Muller on a small LCG (deterministic)
    const auto next = [&seed] { seed = seed * 1664525U + 1013904223U; return (static_cast<double>(seed >> 8) + 0.5) / (1 << 24); };
    return std::sqrt(-2.0 * std::log(next())) * std::cos(6.283185307 * next());
  };
  for (int y = 0; y < 360; y += 2)
    for (int x = 0; x < 640; x += 2) {
      const double u = (x - 320) / 320.0, v = (y - 180) / 320.0;
      const auto d = srf_engine::math::rotate(camera.rotation, {u, v, 1.0});
      if (d.z >= 0) continue;
      double z = -0.3 / d.z;
      if (z > 3.0) continue;
      z += gauss() * 0.005 * z * z;
      points.push_back({static_cast<float>(u * z), static_cast<float>(v * z), static_cast<float>(z)});
    }
  return points;
}

}  // namespace

// Floor seen up close, then from 1.5 m back at a shallow angle: noise there (≈ 1 – 2 cm) must not erase it bit by bit
// (a fixed 2 cm "seen through" threshold and along-the-ray distances thinned it to 60 %)
SRF_TEST(tsdf_map_keeps_floor_seen_far_and_shallow) {
  srf_point_cloud_reconstruction::TsdfOptions options;
  options.device = "cpu";
  srf_point_cloud_reconstruction::TsdfMap map(options);
  std::uint32_t seed = 1;
  const auto region = [&map] {
    std::size_t n = 0;
    for (const auto& p : map.surface().positions) n += p[0] > 0.3F && p[0] < 1.0F && std::abs(p[1]) < 0.3F ? 1 : 0;
    return n;
  };
  const auto near = floor_camera(0.0, 0.6);
  for (int i = 0; i < 15; ++i) map.integrate(noisy_floor(near, seed), {}, near, i * 0.2);
  const std::size_t before = region();
  CHECK(before > 1000);
  const auto far = floor_camera(-1.5, 0.25);
  for (int i = 15; i < 45; ++i) map.integrate(noisy_floor(far, seed), {}, far, i * 0.2);
  CHECK(region() >= before * 9 / 10);
}

SRF_TEST(tsdf_map_smooth_mesh_flattens_bumps_without_shrinking) {  // a noisy 1 cm grid: bumps go, the patch keeps its size and height
  srf_point_cloud_reconstruction::TsdfMesh mesh;
  const int side = 40;
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x) {
      const float bump = ((x * 7 + y * 13) % 5 - 2) * 0.002F;  // +-4 mm, like depth noise on the floor
      mesh.positions.push_back({x * 0.01F, y * 0.01F, 0.5F + bump});
      mesh.normals.push_back({0, 0, 1});
      mesh.colors.push_back({128, 128, 128});
    }
  for (int y = 0; y + 1 < side; ++y)
    for (int x = 0; x + 1 < side; ++x) {
      const auto i = static_cast<std::uint32_t>(y * side + x);
      mesh.triangles.push_back({i, i + 1, i + side + 1});
      mesh.triangles.push_back({i, i + side + 1, i + side});
    }
  const auto spread = [&] {
    double worst = 0.0;
    for (int y = 5; y < side - 5; ++y)
      for (int x = 5; x < side - 5; ++x) worst = std::max(worst, std::abs(mesh.positions[static_cast<std::size_t>(y * side + x)][2] - 0.5));
    return worst;
  };
  const double before = spread();
  srf_point_cloud_reconstruction::smooth_mesh(mesh, 10);
  CHECK(spread() < before / 3.0);                                                       // bumps smoothed out
  CHECK(std::abs(mesh.positions[static_cast<std::size_t>(side * side - 1)][0] - 0.39) < 0.01);  // corner stays (no shrink)
  CHECK(mesh.normals[static_cast<std::size_t>(side * 20 + 20)][2] > 0.99);              // normal still up
}

SRF_TEST(tsdf_map_both_meshers_put_the_wall_facing_the_camera) {  // surface nets and marching cubes: same wall, same facing, marching cubes welds shared edges
  srf_point_cloud_reconstruction::TsdfMap map;
  const srf_engine::msgs::Transform camera;
  std::vector<std::array<std::uint8_t, 3>> colors(scene(false).size(), std::array<std::uint8_t, 3>{200, 40, 40});
  for (int i = 0; i < 5; ++i) map.integrate(scene(false), colors, camera, i * 0.2);
  for (const char* name : {"surface_nets", "marching_cubes"}) {
    const auto mesher = srf_point_cloud_reconstruction::make_surface_mesher(name);
    CHECK(mesher != nullptr);
    if (!mesher) continue;
    CHECK_EQ(std::string(name), mesher->name());
    const auto mesh = map.mesh(*mesher);
    CHECK(mesh.triangles.size() > 1000);
    CHECK_EQ(mesh.positions.size(), mesh.colors.size());
    double worst = 0.0, nz = 0.0;
    for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
      worst = std::max(worst, std::abs(mesh.positions[i][2] - 1.0));
      nz += mesh.normals[i][2];
    }
    CHECK(worst < 0.015);
    CHECK(nz / static_cast<double>(mesh.positions.size()) < -0.9);
    double facing = 0.0;  // triangle winding: front face toward the camera (-z)
    for (const auto& t : mesh.triangles) {
      const auto& a = mesh.positions[t[0]];
      const auto& b = mesh.positions[t[1]];
      const auto& c = mesh.positions[t[2]];
      facing += (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    }
    CHECK(facing < 0.0);
  }
  CHECK(srf_point_cloud_reconstruction::make_surface_mesher("nope") == nullptr);
}
