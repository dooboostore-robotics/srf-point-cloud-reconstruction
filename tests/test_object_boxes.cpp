#include <algorithm>
// find_object_boxes: separate objects on the floor become separate boxes with the right size; walls and the map's walls do not
#include <array>
#include <cmath>
#include <vector>

#include "srf_point_cloud_reconstruction/object_boxes.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"
#include "srf_engine/math.hpp"
#include "test_framework.hpp"

namespace {

void add_box_surface(std::vector<std::array<float, 3>>& points, double cx, double cy, double yaw, double l, double w, double h) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  for (double a = -l / 2; a <= l / 2; a += 0.005)
    for (double b = -w / 2; b <= w / 2; b += 0.005)
      for (double z = 0.0; z <= h; z += 0.005) {
        const bool face = std::abs(a) > l / 2 - 0.005 || std::abs(b) > w / 2 - 0.005 || z > h - 0.005;  // sides and top
        if (face) points.push_back({static_cast<float>(cx + c * a - s * b), static_cast<float>(cy + s * a + c * b), static_cast<float>(z)});
      }
}

}  // namespace

SRF_TEST(object_boxes_finds_separate_floor_objects) {
  std::vector<std::array<float, 3>> points;
  for (double x = -1.0; x <= 1.0; x += 0.01)  // the floor itself (z = 0) is not an object
    for (double y = -1.0; y <= 1.0; y += 0.01) points.push_back({static_cast<float>(x), static_cast<float>(y), 0.0F});
  add_box_surface(points, 0.5, 0.0, 0.5, 0.20, 0.07, 0.10);  // a lying carton, turned 0.5 rad
  add_box_surface(points, -0.4, 0.3, 0.0, 0.066, 0.066, 0.12);  // a can
  add_box_surface(points, 0.0, -0.9, 0.0, 1.8, 0.02, 0.4);    // a wall: too long to be an object
  const auto boxes = srf_point_cloud_reconstruction::find_object_boxes(points);
  CHECK_EQ(std::size_t{2}, boxes.size());
  for (const auto& box : boxes) {
    if (box.x < 0) {  // the standing can: taller than wide — its long axis goes up through the middle
      CHECK(box.standing());
      srf_engine::msgs::Pose pose;
      srf_engine::msgs::Vector3 scale;
      srf_point_cloud_reconstruction::box_pose(box, pose, scale);
      CHECK_NEAR(1.0, std::abs(srf_engine::math::rotate(pose.orientation, {1, 0, 0}).z), 1e-6);  // marker x = long axis = up
      CHECK_NEAR(0.12, scale.x, 0.01);
      CHECK_NEAR(0.06, pose.position.z, 0.01);
    }
    if (box.x > 0) {  // the carton
      CHECK(!box.standing());
      CHECK_NEAR(0.5, box.x, 0.01);
      CHECK_NEAR(0.20, box.length, 0.02);
      CHECK_NEAR(0.07, box.width, 0.02);
      CHECK_NEAR(0.10, box.z_max, 0.01);
      CHECK_NEAR(0.0, box.z_min, 1e-9);
      CHECK_NEAR(0.5, std::fmod(box.yaw + 2 * 3.14159265, 3.14159265), 0.05);
      srf_engine::msgs::Pose pose;
      srf_engine::msgs::Vector3 scale;
      srf_point_cloud_reconstruction::box_pose(box, pose, scale);  // long = the long side on the floor, short = the floor's short side
      const auto x = srf_engine::math::rotate(pose.orientation, {1, 0, 0});
      const auto z = srf_engine::math::rotate(pose.orientation, {0, 0, 1});
      CHECK_NEAR(1.0, std::abs(x.x * std::cos(box.yaw) + x.y * std::sin(box.yaw)), 1e-6);
      CHECK_NEAR(1.0, std::abs(-z.x * std::sin(box.yaw) + z.y * std::cos(box.yaw)), 1e-6);
      CHECK(scale.x >= scale.y && scale.y >= scale.z);
      CHECK_NEAR(box.length, scale.x, 1e-9);
      CHECK_NEAR(box.width, scale.z, 1e-9);
      CHECK_NEAR(0.05, pose.position.z, 0.01);
    }
  }
}

SRF_TEST(object_boxes_skips_what_the_map_already_has) {
  std::vector<std::array<float, 3>> points;
  add_box_surface(points, 0.30, 0.30, 0.0, 0.06, 0.06, 0.10);  // an object the map does not know
  add_box_surface(points, 1.02, 0.50, 0.0, 0.06, 0.06, 0.10);  // a post standing on a wall cell of the map
  srf_engine::msgs::OccupancyGrid map;
  map.info.resolution = 0.05, map.info.width = 40, map.info.height = 40;  // 2 m x 2 m from (0, 0)
  map.data.assign(1600, 0);
  for (int y = 0; y < 40; ++y) map.data[static_cast<std::size_t>(y) * 40 + 20] = 100;  // a wall along x = 1.00 … 1.05
  const srf_point_cloud_reconstruction::MapMask mask(map, 0.05);
  const auto boxes = srf_point_cloud_reconstruction::find_object_boxes(points, {}, &mask);
  CHECK_EQ(std::size_t{1}, boxes.size());
  if (!boxes.empty()) CHECK_NEAR(0.30, boxes[0].x, 0.01);
}

SRF_TEST(object_boxes_keeps_an_object_lying_against_a_wall_whole) {  // a can lying with an end near the wall: the map mask must not shave it, the wall face stays out
  std::vector<std::array<float, 3>> points;
  for (double x = 0.5; x <= 1.5; x += 0.01)  // floor
    for (double y = 0.5; y <= 1.5; y += 0.01)
      if (x < 0.98) points.push_back({static_cast<float>(x), static_cast<float>(y), 0.0F});
  for (double y = 0.5; y <= 1.5; y += 0.005)  // the wall face at x = 0.98, 18 cm tall
    for (double z = 0.0; z <= 0.18; z += 0.005) points.push_back({0.98F, static_cast<float>(y), static_cast<float>(z)});
  add_box_surface(points, 0.89, 1.0, 0.0, 0.12, 0.066, 0.066);  // the can, lying with one end 3 cm off the wall (0.83 … 0.95)
  add_box_surface(points, 0.86, 0.75, 0.0, 0.066, 0.066, 0.066);     // a second can sitting right at the mask edge
  srf_engine::msgs::OccupancyGrid map;
  map.info.resolution = 0.05, map.info.width = 40, map.info.height = 40;
  map.data.assign(1600, 0);
  for (int y = 0; y < 40; ++y) map.data[static_cast<std::size_t>(y) * 40 + 19] = 100;  // the wall cell x = 0.95 … 1.00
  const srf_point_cloud_reconstruction::MapMask mask(map, 0.05);  // blocks x from 0.90 on
  const auto boxes = srf_point_cloud_reconstruction::find_object_boxes(points, {}, &mask);
  const auto can = std::find_if(boxes.begin(), boxes.end(), [](const auto& b) { return std::abs(b.y - 1.0) < 0.05; });
  CHECK(can != boxes.end());
  if (can != boxes.end()) {
    CHECK(can->length > 0.10);  // the whole 12 cm, not the 6 cm left outside the mask
    CHECK(can->x < 0.95);       // the wall face is not part of it
  }
}

SRF_TEST(object_boxes_marker_pose_orders_axes) {  // a flat lid: the short axis goes up
  srf_point_cloud_reconstruction::ObjectBox lid;
  lid.yaw = 0.3, lid.length = 0.10, lid.width = 0.08, lid.z_max = 0.01;
  srf_engine::msgs::Pose pose;
  srf_engine::msgs::Vector3 scale;
  srf_point_cloud_reconstruction::box_pose(lid, pose, scale);
  CHECK_NEAR(1.0, std::abs(srf_engine::math::rotate(pose.orientation, {0, 0, 1}).z), 1e-6);
  CHECK_NEAR(0.10, scale.x, 1e-9);
  CHECK_NEAR(0.01, scale.z, 1e-9);
}

SRF_TEST(object_boxes_measure_from_the_rebuilt_floor) {  // the rebuilt floor sits 2.5 cm high on one side and 1 cm low on the other
  std::vector<std::array<float, 3>> points;
  const auto floor_z = [](double x) { return x < 0 ? 0.025 : -0.01; };
  for (double x = -1.0; x <= 1.0; x += 0.01)
    for (double y = -1.0; y <= 1.0; y += 0.01) points.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(floor_z(x))});
  std::vector<std::array<float, 3>> can;
  add_box_surface(can, 0.5, 0.3, 0.0, 0.066, 0.066, 0.12);  // a can standing on the low side
  for (auto p : can) p[2] += -0.01F, points.push_back(p);
  srf_point_cloud_reconstruction::FloorInfo floor;
  const auto boxes = srf_point_cloud_reconstruction::find_object_boxes(points, {}, nullptr, &floor);
  CHECK_EQ(std::size_t{1}, boxes.size());  // the raised floor is not an object
  // what the screen draws: one floor height per 20 cm cell, the raised side reads 2.5 cm and the low side -1 cm
  CHECK(floor.cells.size() >= 100);  // 2 m x 2 m (the edge row at exactly 1.0 m may add a few)
  CHECK_NEAR(0.025, floor.highest, 0.002);
  CHECK_NEAR(-0.01, floor.lowest, 0.002);
  for (const auto& cell : floor.cells) CHECK_NEAR(cell.x < 0 ? 0.025 : -0.01, cell.z, 0.002);
  if (!boxes.empty()) {
    CHECK_NEAR(0.5, boxes[0].x, 0.01);
    CHECK_NEAR(-0.01, boxes[0].z_min, 0.005);  // standing on the floor where it is
    CHECK_NEAR(0.12, boxes[0].z_max - boxes[0].z_min, 0.01);
  }
}

SRF_TEST(object_boxes_keep_an_object_whose_floor_is_mostly_hidden) {  // the robot hides the floor around a lying can: few floor points, many can points
  std::vector<std::array<float, 3>> points;
  for (double x = -1.0; x <= 1.0; x += 0.01)
    for (double y = -1.0; y <= 1.0; y += 0.01) {
      const bool hidden = x > 0.3 && x < 0.7 && y > -0.2 && y < 0.2 && !(std::abs(x - 0.5) > 0.17 || std::abs(y) > 0.17);  // a hole in the floor around the can
      if (!hidden) points.push_back({static_cast<float>(x), static_cast<float>(y), 0.0F});
    }
  std::vector<std::array<float, 3>> can;
  add_box_surface(can, 0.5, 0.0, 0.0, 0.12, 0.066, 0.05);  // lying can, 5 cm tall
  for (int k = 0; k < 3; ++k) points.insert(points.end(), can.begin(), can.end());  // seen many times: can points outnumber the floor left in its cell
  const auto boxes = srf_point_cloud_reconstruction::find_object_boxes(points);
  CHECK_EQ(std::size_t{1}, boxes.size());
  if (!boxes.empty()) CHECK_NEAR(0.05, boxes[0].z_max - boxes[0].z_min, 0.01);  // still 5 cm, not shaved to 1 cm
}

SRF_TEST(object_boxes_smoothed_surface_keeps_a_lying_can_tall_and_the_floor_flat) {  // smoothing the 1 cm surface: floor bumps go, the can keeps its height
  srf_point_cloud_reconstruction::TsdfSurface surface;
  for (double x = -0.5; x <= 0.5; x += 0.01)  // floor with +-4 mm depth noise, one point per 1 cm voxel
    for (double y = -0.5; y <= 0.5; y += 0.01) {
      const int i = static_cast<int>(std::lround(x * 100)), j = static_cast<int>(std::lround(y * 100));
      surface.positions.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>((((i * 7 + j * 13) % 5 + 5) % 5 - 2) * 0.002)});
    }
  std::vector<std::array<float, 3>> can;
  add_box_surface(can, 0.2, 0.1, 0.0, 0.12, 0.066, 0.066);  // a lying can, 6.6 cm tall
  for (const auto& p : can) surface.positions.push_back(p);
  srf_point_cloud_reconstruction::smooth_surface(surface, 0.01, 10);
  srf_point_cloud_reconstruction::FloorInfo floor;
  const auto boxes = srf_point_cloud_reconstruction::find_object_boxes(surface.positions, {}, nullptr, &floor);
  CHECK_EQ(boxes.size(), std::size_t{1});
  if (!boxes.empty()) CHECK(boxes[0].z_max - boxes[0].z_min > 0.05);  // height above the floor survives
}
