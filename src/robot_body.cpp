#include "srf_point_cloud_reconstruction/robot_body.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#include "srf_engine/math.hpp"

namespace srf_point_cloud_reconstruction {
namespace {

std::string resolve(const std::string& filename, const std::string& package_path) {
  constexpr std::string_view kPackage = "package://", kFile = "file://";
  if (filename.rfind(kFile, 0) == 0) return filename.substr(kFile.size());
  if (filename.rfind(kPackage, 0) == 0) return (std::filesystem::path(package_path) / filename.substr(kPackage.size())).string();
  return filename;
}

// STL (binary · ASCII) 꼭짓점의 외곽 상자. 못 읽으면 false
bool stl_bounds(const std::string& path, std::array<double, 3>& lo, std::array<double, 3>& hi) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  lo.fill(std::numeric_limits<double>::infinity());
  hi.fill(-std::numeric_limits<double>::infinity());
  const auto add = [&](double x, double y, double z) {
    const double v[3] = {x, y, z};
    for (int k = 0; k < 3; ++k) lo[k] = std::min(lo[k], v[k]), hi[k] = std::max(hi[k], v[k]);
  };
  std::uint32_t n = 0;
  if (data.size() >= 84) std::memcpy(&n, data.data() + 80, 4);
  if (data.size() >= 84 && data.size() == 84 + std::size_t{n} * 50) {  // binary: 삼각형마다 법선 12 + 꼭짓점 36 + 2
    for (std::uint32_t i = 0; i < n; ++i)
      for (int v = 0; v < 3; ++v) {
        float p[3];
        std::memcpy(p, data.data() + 84 + std::size_t{i} * 50 + 12 + v * 12, 12);
        add(p[0], p[1], p[2]);
      }
  } else {  // ASCII: "vertex x y z"
    std::istringstream text(data);
    std::string word;
    while (text >> word)
      if (word == "vertex") {
        double x = 0, y = 0, z = 0;
        text >> x >> y >> z;
        add(x, y, z);
      }
  }
  return lo[0] <= hi[0];
}

srf_engine::msgs::Transform origin_of(const srf_engine::UrdfVisual& v) {
  srf_engine::msgs::Transform t;
  t.translation = {v.xyz[0], v.xyz[1], v.xyz[2]};
  t.rotation = srf_engine::math::from_rpy(v.rpy[0], v.rpy[1], v.rpy[2]);
  return t;
}

}  // namespace

std::vector<BodyShape> body_shapes(const srf_engine::UrdfRobot& robot, const std::string& package_path, std::string& warnings) {
  using G = srf_engine::UrdfGeometryType;
  std::vector<BodyShape> shapes;
  for (const auto& link : robot.links)
    for (const auto& c : link.collisions) {
      BodyShape s;
      s.link = link.name;
      s.link_from_shape = origin_of(c);
      const auto& g = c.geometry;
      if (g.type == G::Box) {
        s.half = {g.size[0] / 2, g.size[1] / 2, g.size[2] / 2};
      } else if (g.type == G::Cylinder) {
        s.kind = BodyShape::Kind::Cylinder, s.half = {g.radius, g.radius, g.length / 2};
      } else if (g.type == G::Sphere) {
        s.kind = BodyShape::Kind::Sphere, s.half = {g.radius, g.radius, g.radius};
      } else if (g.type == G::Mesh) {
        std::array<double, 3> lo{}, hi{};
        const std::string path = resolve(g.filename, package_path);
        if (!stl_bounds(path, lo, hi)) {
          warnings += "mesh " + path + " 를 못 읽었다; ";
          continue;
        }
        srf_engine::msgs::Transform center;  // 메시 좌표의 외곽 상자 가운데 (scale 곱해서)
        center.translation = {(lo[0] + hi[0]) / 2 * g.scale[0], (lo[1] + hi[1]) / 2 * g.scale[1], (lo[2] + hi[2]) / 2 * g.scale[2]};
        s.link_from_shape = srf_engine::math::compose(s.link_from_shape, center);
        for (int k = 0; k < 3; ++k) s.half[static_cast<std::size_t>(k)] = (hi[k] - lo[k]) / 2 * std::abs(g.scale[k]);
      } else {
        continue;
      }
      shapes.push_back(std::move(s));
    }
  return shapes;
}

bool inside(const BodyShape& shape, const srf_engine::msgs::Vector3& p, double padding) {
  const auto& h = shape.half;
  switch (shape.kind) {
    case BodyShape::Kind::Box:
      return std::abs(p.x) <= h[0] + padding && std::abs(p.y) <= h[1] + padding && std::abs(p.z) <= h[2] + padding;
    case BodyShape::Kind::Cylinder:
      return std::hypot(p.x, p.y) <= h[0] + padding && std::abs(p.z) <= h[2] + padding;
    case BodyShape::Kind::Sphere:
      return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) <= h[0] + padding;
  }
  return false;
}

}  // namespace srf_point_cloud_reconstruction
