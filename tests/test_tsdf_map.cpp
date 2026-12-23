// TsdfMap: a box in front of a wall becomes surface, and disappears once the camera sees the wall through where it was
#include <array>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "srf_engine/math.hpp"
#include "srf_point_cloud_reconstruction/surface_cache.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace {

SRF_TEST(loaded_surface_fills_only_the_cells_not_seen_now) {
  using srf_point_cloud_reconstruction::TsdfSurface;
  TsdfSurface live{{{0.011F, 0.0F, 0.0F}}, {{1, 1, 1}}};
  const TsdfSurface base{{{0.019F, 0.005F, 0.0F}, {0.5F, 0.0F, 0.0F}}, {{9, 9, 9}, {7, 7, 7}}};  // first: same 1 cm cell as the live point
  srf_point_cloud_reconstruction::append_uncovered(live, base, 0.01);
  CHECK(live.positions.size() == 2 && live.colors.size() == 2);
  CHECK((live.colors[0] == std::array<std::uint8_t, 3>{1, 1, 1}) && (live.colors[1] == std::array<std::uint8_t, 3>{7, 7, 7}));
}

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

SRF_TEST(tsdf_map_far_measurements_only_clear) {  // the wall (1 m) is past max_range: it clears the moved box only when clear_range reaches it
  for (const double clear_range : {0.0, 2.0}) {
    srf_point_cloud_reconstruction::TsdfOptions options;
    options.device = "cpu";
    options.max_range = 0.85;
    options.clear_range = clear_range;
    srf_point_cloud_reconstruction::TsdfMap map(options);
    const srf_engine::msgs::Transform camera;
    for (int i = 0; i < 5; ++i) map.integrate(scene(true), {}, camera, i * 0.2);
    CHECK(near_points(map.surface()) > 100);
    for (int i = 5; i < 20; ++i) map.integrate(scene(false), {}, camera, i * 0.2);
    const auto surface = map.surface();
    if (clear_range > 0.0) CHECK_EQ(std::size_t{0}, surface.positions.size());  // box cleared, and the far wall never becomes surface
    else CHECK(near_points(surface) > 100);                                      // off: the far wall is ignored, the box stays
  }
}

SRF_TEST(tsdf_map_clear_only_frames_clear_but_never_build) {  // a colourless sensor (lidar) seeing through the moved box clears it, seeing the box keeps it
  srf_point_cloud_reconstruction::TsdfOptions options;
  options.device = "cpu";
  srf_point_cloud_reconstruction::TsdfMap map(options);
  const srf_engine::msgs::Transform camera;
  for (int i = 0; i < 5; ++i) map.integrate(scene(true), {}, camera, i * 0.2);
  const auto before = map.surface();
  for (int i = 5; i < 15; ++i) map.integrate(scene(true), {}, camera, i * 0.2, true);
  CHECK(near_points(map.surface()) >= near_points(before) * 9 / 10);  // still there: clear-only frames do not touch the surface they hit
  srf_point_cloud_reconstruction::TsdfMap empty(options);
  for (int i = 0; i < 5; ++i) empty.integrate(scene(false), {}, camera, i * 0.2, true);
  CHECK_EQ(std::size_t{0}, empty.surface().positions.size());  // and never build anything
  for (int i = 15; i < 30; ++i) map.integrate(scene(false), {}, camera, i * 0.2, true);
  CHECK_EQ(std::size_t{0}, near_points(map.surface()));  // seen through: gone
}

static void clear_360_ball(const char* DEVICE) {  // 카메라가 쌓은 공을 치운 뒤 등진 채 라이다 (아무것도 안 맞음) 로만 지운다
  srf_point_cloud_reconstruction::TsdfOptions options;
  options.device = DEVICE, options.voxel_size = 0.05, options.truncation = 0.15, options.max_range = 3.0, options.clear_range = 10.0;
  srf_point_cloud_reconstruction::TsdfMap map(options);
  srf_engine::msgs::Transform camera;  // 광학 (z 앞) 이 map +x 를 본다
  camera.rotation = {0.5, -0.5, 0.5, -0.5};  // x, y, z, w
  std::vector<std::array<float, 3>> ball;  // 광학 좌표의 공 (가운데 z 2.5 m, 반지름 0.7) 앞면
  for (double u = -0.5; u <= 0.5; u += 0.004)
    for (double v = -0.5; v <= 0.5; v += 0.004) {
      const double n = std::sqrt(u * u + v * v + 1.0), dx = u / n, dy = v / n, dz = 1.0 / n;
      const double b = dz * 2.5, disc = b * b - (2.5 * 2.5 - 0.7 * 0.7);
      if (disc < 0) continue;
      const double t = b - std::sqrt(disc);
      ball.push_back({static_cast<float>(dx * t), static_cast<float>(dy * t), static_cast<float>(dz * t)});
    }
  for (int i = 0; i < 10; ++i) map.integrate(ball, {}, camera, i * 0.2);
  const auto near_ball = [&] {
    std::size_t n = 0;
    for (const auto& p : map.surface().positions) n += std::hypot(p[0] - 2.5F, p[1], p[2]) < 0.8F;
    return n;
  };
  const std::size_t built = near_ball();
  CHECK(built > 100);
  std::vector<std::array<float, 3>> nothing;
  srf_point_cloud_reconstruction::add_lidar_misses(nothing, 5.0, -15.0, 15.0);
  for (int i = 0; i < 30; ++i) map.clear_360(nothing, srf_engine::msgs::Transform{}, 2.0 + i * 0.2);
  const std::size_t left = near_ball();
  std::printf("  %s: ball built %zu → left %zu\n", map.backend_name().c_str(), built, left);
  CHECK(left * 10 <= built);
}
// 공을 옆으로 0.4 m 옮겨 다시 보면: 새 공 속에 갇힌 옛 표면은 occluded_clear 일 때만 지워진다. 공 뒤 1.5 m 넘는 벽은 남는다
static void moved_ball(const char* device, double occluded_clear, bool expect_cleared) {
  srf_point_cloud_reconstruction::TsdfOptions options;
  options.device = device, options.voxel_size = 0.05, options.truncation = 0.15, options.max_range = 6.0, options.occluded_clear = occluded_clear;
  srf_point_cloud_reconstruction::TsdfMap map(options);
  const srf_engine::msgs::Transform camera;  // 광학 = map (z 앞)
  const auto view = [](double cx) {  // 공 (가운데 (cx, 0, 2.5), 반지름 0.7) + 그 뒤 z 4.5 의 벽
    std::vector<std::array<float, 3>> out;
    for (double u = -0.6; u <= 0.6; u += 0.004)
      for (double v = -0.4; v <= 0.4; v += 0.004) {
        const double n = std::sqrt(u * u + v * v + 1.0), dx = u / n, dy = v / n, dz = 1.0 / n;
        const double b = dx * cx + dz * 2.5, disc = b * b - (cx * cx + 2.5 * 2.5 - 0.7 * 0.7);
        const double t = disc >= 0 ? b - std::sqrt(disc) : 4.5 / dz;
        out.push_back({static_cast<float>(dx * t), static_cast<float>(dy * t), static_cast<float>(dz * t)});
      }
    return out;
  };
  for (int i = 0; i < 10; ++i) map.integrate(view(0.0), {}, camera, i * 0.2);
  for (int i = 10; i < 25; ++i) map.integrate(view(0.4), {}, camera, i * 0.2);
  std::size_t trapped = 0, wall = 0;  // 새 공 속 (겉에서 truncation + 3σ 넘게, 0.25 m 안쪽) 의 표면 점 · 벽 점
  for (const auto& p : map.surface().positions) {
    trapped += std::hypot(p[0] - 0.4F, p[1], p[2] - 2.5F) < 0.45F;
    wall += p[2] > 4.3F;
  }
  std::printf("  %s occluded_clear %.1f: trapped %zu · wall %zu\n", map.backend_name().c_str(), occluded_clear, trapped, wall);
  CHECK(expect_cleared ? trapped == 0 : trapped > 10);
  CHECK(wall > 1000);
}
SRF_TEST(tsdf_map_moved_ball_keeps_old_surface_inside_by_default) { moved_ball("cpu", 0.0, false); }
SRF_TEST(tsdf_map_occluded_clear_removes_old_surface_inside_the_moved_ball) { moved_ball("cpu", 1.5, true); }
SRF_TEST(tsdf_map_occluded_clear_on_the_device) { moved_ball("auto", 1.5, true); }

SRF_TEST(tsdf_map_clear_360_removes_a_moved_ball_seen_only_by_the_lidar) { clear_360_ball("cpu"); }
SRF_TEST(tsdf_map_clear_360_removes_a_moved_ball_seen_only_by_the_lidar_on_the_device) { clear_360_ball("auto"); }  // 장치 없으면 cpu

SRF_TEST(lidar_misses_fill_only_the_empty_directions) {
  std::vector<std::array<float, 3>> points = {{2.0F, 0.0F, 0.0F}};  // 한 점: 앞 (0°), 줄 0° 에 맞았다
  srf_point_cloud_reconstruction::add_lidar_misses(points, 5.0, -2.0, 2.0);  // 줄 -2 · 0 · 2° × 360 칸 = 1080, 맞은 칸 (앞과 그 양옆) 3 개 빼고
  CHECK_EQ(std::size_t{1 + 1080 - 3}, points.size());
  for (std::size_t i = 1; i < points.size(); ++i) {
    const auto& p = points[i];
    CHECK(std::abs(std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) - 5.0F) < 1e-3F);
    CHECK(!(p[0] > 4.9F && std::abs(p[1]) < 0.05F && std::abs(p[2]) < 0.05F));  // 맞은 방향엔 가짜 점이 없다
  }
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
// Points without colour (rgb 0, pointcloud.allow_no_texture_points) build the wall but leave its colour alone; never coloured = grey, and the first colour replaces the grey
SRF_TEST(tsdf_map_points_without_colour_only_build_the_shape) {
  using Color = std::array<std::uint8_t, 3>;
  const auto wall = scene(false);
  const std::vector<Color> none(wall.size(), Color{0, 0, 0}), red(wall.size(), Color{200, 40, 20});
  for (const char* device : {"cpu", "auto"}) {
    srf_point_cloud_reconstruction::TsdfOptions options;
    options.device = device;
    const srf_engine::msgs::Transform camera;
    const auto only = [&](const srf_point_cloud_reconstruction::TsdfMap& map, const Color& want) {
      const auto surface = map.surface();
      const auto nets = map.mesh(), cubes = map.mesh(srf_point_cloud_reconstruction::MarchingCubesMesher{});
      CHECK(surface.colors.size() > 1000 && nets.colors.size() > 1000 && cubes.colors.size() > 1000);
      std::size_t other = 0;
      for (const auto* colors : {&surface.colors, &nets.colors, &cubes.colors})
        for (const auto& c : *colors)
          for (std::size_t k = 0; k < 3; ++k) other += std::abs(int{c[k]} - int{want[k]}) > 1 ? 1 : 0;
      CHECK_EQ(std::size_t{0}, other);
    };
    srf_point_cloud_reconstruction::TsdfMap map(options);
    int frame = 0;
    const auto look = [&](const std::vector<Color>& colors) {
      for (int i = 0; i < 6; ++i) map.integrate(wall, colors, camera, 0.2 * frame++);
    };
    look(none);
    only(map, {160, 160, 160});
    map.integrate(wall, red, camera, 0.2 * frame++);
    only(map, red[0]);
    look(none);
    only(map, red[0]);
  }
}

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

SRF_TEST(tsdf_map_fill_holes_closes_only_small_holes) {  // a 1 cm grid with a 4 cm and a 20 cm hole and a loose patch: only the small hole closes
  srf_point_cloud_reconstruction::TsdfMesh mesh;
  const int side = 60;
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x) mesh.positions.push_back({x * 0.01F, y * 0.01F, 0.5F}), mesh.normals.push_back({0, 0, 1}), mesh.colors.push_back({128, 128, 128});
  const auto open = [](int x, int y) { return (x >= 5 && x < 9 && y >= 5 && y < 9) || (x >= 25 && x < 45 && y >= 25 && y < 45) || x == 50; };  // x == 50: a strip that leaves the patch x 51..59 loose
  for (int y = 0; y + 1 < side; ++y)
    for (int x = 0; x + 1 < side; ++x) {
      if (open(x, y) || (x > 50 && y > 3)) continue;  // the loose patch is 8 x 4 cm: its outline is small, yet not a hole
      const auto i = static_cast<std::uint32_t>(y * side + x);
      mesh.triangles.push_back({i, i + 1, i + side + 1}), mesh.triangles.push_back({i, i + side + 1, i + side});
    }
  const std::size_t seen = mesh.triangles.size();
  auto off = mesh;
  srf_point_cloud_reconstruction::fill_holes(off, 0.0);
  CHECK_EQ(seen, off.triangles.size());
  srf_point_cloud_reconstruction::fill_holes(mesh, 0.10);
  CHECK_EQ(std::size_t{14}, mesh.filled);  // 16 edges around the 4 x 4 cm hole → 14 triangles
  CHECK_EQ(seen + 14, mesh.triangles.size());
  double area = 0.0;
  for (std::size_t t = seen; t < mesh.triangles.size(); ++t) {
    const auto &a = mesh.positions[mesh.triangles[t][0]], &b = mesh.positions[mesh.triangles[t][1]], &c = mesh.positions[mesh.triangles[t][2]];
    const double up = (double{b[0]} - a[0]) * (double{c[1]} - a[1]) - (double{b[1]} - a[1]) * (double{c[0]} - a[0]);
    CHECK(up >= -1e-9);  // same side as the surface around it
    area += up / 2.0;
  }
  CHECK(std::abs(area - 0.0016) < 1e-5);
}

SRF_TEST(tsdf_map_fill_holes_makes_the_same_triangles_as_the_viewers) {  // the same bumpy sheet and numbers as in srf-viz tests/core/test_hole_fill.cpp and tests/test_hole_fill.mjs; a fin at each corner of the 4 cm hole makes edges of three faces
  const int side = 60;
  std::uint32_t seed = 1;
  srf_point_cloud_reconstruction::TsdfMesh sheet;
  const auto vertex = [&sheet](double x, double y, double z) {
    sheet.positions.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)}), sheet.colors.push_back({128, 128, 128});
    return static_cast<std::uint32_t>(sheet.positions.size() - 1);
  };
  std::vector<double> lift(static_cast<std::size_t>(side * side));
  for (auto& v : lift) seed = seed * 1103515245U + 12345U, v = (seed >> 16) * 0.02 / 65536;
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x) vertex(x * 0.01, y * 0.01, 0.5 + lift[static_cast<std::size_t>(y * side + x)]);
  const auto at = [](int x, int y) { return static_cast<std::uint32_t>(y * side + x); };
  for (int y = 0; y + 1 < side; ++y)
    for (int x = 0; x + 1 < side; ++x) {
      if ((x >= 5 && x < 9 && y >= 5 && y < 9) || (x >= 25 && x < 45 && y >= 25 && y < 45) || x == 50 || (x > 50 && y > 3)) continue;
      sheet.triangles.push_back({at(x, y), at(x + 1, y), at(x + 1, y + 1)}), sheet.triangles.push_back({at(x, y), at(x + 1, y + 1), at(x, y + 1)});
    }
  for (const auto& [x, y, away] : {std::array<int, 3>{5, 5, -1}, {9, 5, 1}, {5, 9, -1}, {9, 9, 1}})
    sheet.triangles.push_back({at(x + away, y), at(x, y), vertex(x * 0.01, y * 0.01, 0.51 + lift[at(x, y)])});
  sheet.triangles.push_back({at(15, 15), at(16, 16), at(16, 15)});  // a face turned over on itself: its outline must not be covered again
  srf_point_cloud_reconstruction::recompute_normals(sheet);
  const auto check = [&sheet](double diameter, std::size_t count, std::uint32_t digest) {
    auto mesh = sheet;
    srf_point_cloud_reconstruction::fill_holes(mesh, diameter);
    std::uint32_t sum = 0;
    for (std::size_t t = sheet.triangles.size(); t < mesh.triangles.size(); ++t) {
      std::array<std::uint32_t, 3> v{};
      for (std::size_t k = 0; k < 3; ++k) {
        const auto& p = mesh.positions[mesh.triangles[t][k]];
        v[k] = static_cast<std::uint32_t>(std::lround(p[0] * 100.0F) + 100 * std::lround(p[1] * 100.0F));
      }
      std::rotate(v.begin(), std::min_element(v.begin(), v.end()), v.end());
      std::uint32_t hash = 2166136261U;
      for (const auto i : v) hash = (hash ^ i) * 16777619U;
      sum += hash;
    }
    CHECK_EQ(count, mesh.filled);
    CHECK_EQ(digest, sum);
  };
  check(0.1, 14, 959097545U);
  check(0.3, 92, 1454565287U);
}

SRF_TEST(tsdf_map_closed_mesh_covers_what_is_hidden_but_not_the_ceiling) {  // a crate on a floor seen from above and in front: the floor behind it is covered, seen space stays empty, no lid over the room
  namespace math = srf_engine::math;
  srf_point_cloud_reconstruction::TsdfOptions options;
  options.device = "cpu", options.voxel_size = 0.02, options.truncation = 0.06;
  srf_point_cloud_reconstruction::TsdfMap map(options);
  srf_engine::msgs::Transform camera;  // 1.2 m high, 35 deg down, looking along +x
  camera.translation = {0.0, 0.0, 1.2};
  camera.rotation = math::multiply(math::from_rpy(0.0, 35.0 * M_PI / 180.0, 0.0), math::from_rpy(-M_PI / 2, 0.0, -M_PI / 2));
  std::vector<std::array<float, 3>> points;
  for (double v = -0.5; v <= 0.5; v += 0.005)
    for (double u = -0.6; u <= 0.6; u += 0.005) {
      const auto d = math::rotate(camera.rotation, {u, v, 1.0});
      double z = d.z < -1e-6 ? 1.2 / -d.z : 1e9;  // floor
      if (const double top = 0.8 / -d.z; d.z < 0.0 && std::abs(d.x * top - 1.4) < 0.2 && std::abs(d.y * top) < 0.2) z = std::min(z, top);  // crate 0.4 m high, x 1.2 ~ 1.6
      if (const double front = 1.2 / d.x; d.x > 0.0 && std::abs(d.y * front) < 0.2 && 1.2 + d.z * front > 0.0 && 1.2 + d.z * front < 0.4) z = std::min(z, front);
      if (z < 3.5) points.push_back({static_cast<float>(u * z), static_cast<float>(v * z), static_cast<float>(z)});
    }
  const std::vector<std::array<std::uint8_t, 3>> colors(points.size(), std::array<std::uint8_t, 3>{200, 40, 40});
  CHECK(map.closed_mesh().triangles.empty());  // free space is not kept unless asked
  map.carve_free_space(true);
  for (int i = 0; i < 5; ++i) map.integrate(points, colors, camera, i * 0.2);
  const auto mesh = map.closed_mesh(), open = map.mesh();
  CHECK(mesh.filled > 0 && mesh.filled < mesh.triangles.size());
  const auto covers = [](const srf_point_cloud_reconstruction::TsdfMesh& m, float x) {  // something to stand on at (x, 0): an upward triangle over that point
    for (const auto& t : m.triangles) {
      const auto &a = m.positions[t[0]], &b = m.positions[t[1]], &c = m.positions[t[2]];
      const auto side = [x](const std::array<float, 3>& p, const std::array<float, 3>& q) { return (q[0] - p[0]) * (0.0F - p[1]) - (q[1] - p[1]) * (x - p[0]); };
      if (side(a, b) >= 0.0F && side(b, c) >= 0.0F && side(c, a) >= 0.0F && side(a, b) + side(b, c) + side(c, a) > 0.0F) return true;
    }
    return false;
  };
  CHECK(!covers(open, 1.9F));  // the shadow of the crate
  for (const float x : {0.9F, 1.05F, 1.3F, 1.5F, 1.7F, 1.9F, 2.1F, 2.6F}) CHECK(covers(mesh, x));
  for (const auto& t : mesh.triangles) {
    const auto &a = mesh.positions[t[0]], &b = mesh.positions[t[1]], &c = mesh.positions[t[2]];
    const float up = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    CHECK(!(up < -1e-5F && a[2] > 0.5F));  // no lid
    CHECK(a[2] < 0.5F);                    // nothing invented in the seen air above the crate
  }
  for (const auto& t : mesh.triangles) CHECK(mesh.colors[t[0]][0] > 150 && mesh.colors[t[0]][1] < 90);  // filled area takes the colour around it
}

SRF_TEST(surface_cache_redoes_only_what_changed_and_gets_the_same_surface) {  // walking past a wavy wall: blocks out of view are kept, the result is what a full pass gives
  srf_point_cloud_reconstruction::TsdfOptions options;
  options.device = "cpu", options.voxel_size = 0.02, options.truncation = 0.06;
  srf_point_cloud_reconstruction::TsdfMap map(options);
  srf_point_cloud_reconstruction::SurfaceCache cache;
  std::vector<std::array<float, 3>> points;
  for (int k = 0; k < 24; ++k) {
    srf_engine::msgs::Transform camera;
    camera.translation.x = 0.25 * k;
    points.clear();
    for (double v = -0.5; v <= 0.5; v += 0.006)
      for (double u = -0.5; u <= 0.5; u += 0.006) {
        const double z = 1.2 + 0.03 * std::sin(5.0 * (u * 1.2 + camera.translation.x)) + ((k + static_cast<int>(u * 100) * 7) % 5) * 0.001;
        points.push_back({static_cast<float>(u * z), static_cast<float>(v * z), static_cast<float>(z)});
      }
    map.integrate(points, {}, camera, k * 0.2);
    if (k % 3 != 2) continue;
    const auto revision = map.revision();
    auto part = cache.update(map, 10, 0.5, -0.53);
    auto full = map.surface();
    srf_point_cloud_reconstruction::smooth_surface(full, options.voxel_size, 10);
    CHECK_EQ(full.positions.size(), part.positions.size());
    CHECK(map.changed_since(revision).empty());
    if (k > 12) CHECK(map.changed_since(revision - 3).size() * 4 < map.blocks() * 3);  // most of the wall was left alone
    std::sort(part.positions.begin(), part.positions.end()), std::sort(full.positions.begin(), full.positions.end());
    double worst = 0.0;
    std::map<std::array<long, 3>, int> cells;  // same points within a millimetre, whatever their order
    for (const auto& p : full.positions)
      for (int d = 0; d < 27; ++d) ++cells[{std::lround(p[0] * 1000) + d % 3 - 1, std::lround(p[1] * 1000) + d / 3 % 3 - 1, std::lround(p[2] * 1000) + d / 9 - 1}];
    for (const auto& p : part.positions) worst += cells.count({std::lround(p[0] * 1000), std::lround(p[1] * 1000), std::lround(p[2] * 1000)}) == 0;
    CHECK_EQ(0.0, worst);
  }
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
