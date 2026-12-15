// body_shapes · inside: a URDF's collision boxes, cylinders and (STL) meshes become shapes in their link's frame
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#include "srf_engine/math.hpp"
#include "srf_engine/urdf.hpp"
#include "srf_point_cloud_reconstruction/robot_body.hpp"
#include "test_framework.hpp"

using namespace srf_point_cloud_reconstruction;

SRF_TEST(robot_body_shapes_from_urdf) {
  // binary STL: one triangle spanning (0,0,0) … (2,4,6) mm, scaled to m
  const auto dir = std::filesystem::temp_directory_path() / "srf_pcr_body" / "pkg" / "meshes";
  std::filesystem::create_directories(dir);
  {
    std::ofstream out(dir / "part.stl", std::ios::binary);
    char header[80] = {};
    out.write(header, 80);
    const std::uint32_t n = 1;
    out.write(reinterpret_cast<const char*>(&n), 4);
    const float tri[12] = {0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 4, 6};
    out.write(reinterpret_cast<const char*>(tri), 48);
    const std::uint16_t attr = 0;
    out.write(reinterpret_cast<const char*>(&attr), 2);
  }
  const auto robot = srf_engine::parse_urdf(R"(<robot name="r">
    <link name="base"><collision><origin xyz="0 0 0.1"/><geometry><box size="0.2 0.2 0.1"/></geometry></collision></link>
    <link name="finger"><collision><geometry><mesh filename="package://pkg/meshes/part.stl" scale="0.001 0.001 0.001"/></geometry></collision>
                        <collision><geometry><cylinder radius="0.03" length="0.02"/></geometry></collision></link>
    <joint name="j" type="fixed"><parent link="base"/><child link="finger"/></joint></robot>)");
  std::string warnings;
  const auto shapes = body_shapes(robot, (std::filesystem::temp_directory_path() / "srf_pcr_body").string(), warnings);
  CHECK(warnings.empty());
  CHECK_EQ(std::size_t{3}, shapes.size());
  const auto in_link = [&](const BodyShape& s, double x, double y, double z, double pad) {  // link-frame point → shape frame
    return inside(s, srf_engine::math::apply(srf_engine::math::inverse(s.link_from_shape), srf_engine::msgs::Vector3{x, y, z}), pad);
  };
  CHECK(in_link(shapes[0], 0.09, 0.0, 0.14, 0.0));    // inside the box (z 0.05 … 0.15)
  CHECK(!in_link(shapes[0], 0.0, 0.0, 0.17, 0.0));    // above it
  CHECK(in_link(shapes[0], 0.0, 0.0, 0.17, 0.03));    // … unless padded
  CHECK(in_link(shapes[1], 0.001, 0.002, 0.003, 0.0));  // mesh bounds 0 … (2, 4, 6) mm
  CHECK(!in_link(shapes[1], 0.004, 0.002, 0.003, 0.0));
  CHECK(in_link(shapes[2], 0.02, 0.02, 0.0, 0.0));    // cylinder r 3 cm
  CHECK(!in_link(shapes[2], 0.03, 0.03, 0.0, 0.0));
}
