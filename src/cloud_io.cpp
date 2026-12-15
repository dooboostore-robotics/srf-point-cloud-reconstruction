#include "srf_point_cloud_reconstruction/cloud_io.hpp"

#include <cstring>

namespace srf_point_cloud_reconstruction {

bool read_cloud(const srf_engine::msgs::PointCloud2& cloud, std::vector<std::array<float, 3>>& points,
                std::vector<std::array<std::uint8_t, 3>>& colors) {
  const auto field = [&](const char* name) -> const srf_engine::msgs::PointField* {
    for (const auto& f : cloud.fields)
      if (f.name == name && f.datatype == srf_engine::msgs::PointField::FLOAT32) return &f;
    return nullptr;
  };
  const auto* fx = field("x");
  const auto* fy = field("y");
  const auto* fz = field("z");
  const auto* frgb = field("rgb");
  const std::size_t count = static_cast<std::size_t>(cloud.width) * cloud.height;
  if (fx == nullptr || fy == nullptr || fz == nullptr || cloud.is_bigendian || cloud.point_step == 0 ||
      cloud.data.size() < count * cloud.point_step)
    return false;
  points.resize(count);
  colors.resize(count);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint8_t* p = cloud.data.data() + i * cloud.point_step;
    std::memcpy(&points[i][0], p + fx->offset, 4);
    std::memcpy(&points[i][1], p + fy->offset, 4);
    std::memcpy(&points[i][2], p + fz->offset, 4);
    std::uint32_t rgb = 0xb4b4b4;
    if (frgb != nullptr) std::memcpy(&rgb, p + frgb->offset, 4);
    colors[i] = {static_cast<std::uint8_t>((rgb >> 16) & 255), static_cast<std::uint8_t>((rgb >> 8) & 255), static_cast<std::uint8_t>(rgb & 255)};
  }
  return true;
}

srf_engine::msgs::PointCloud2 make_cloud(const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>& colors,
                                         const std::string& frame_id, double stamp) {
  using srf_engine::msgs::PointField;
  srf_engine::msgs::PointCloud2 cloud;
  cloud.header.frame_id = frame_id;
  cloud.header.stamp = stamp;
  cloud.width = static_cast<std::uint32_t>(points.size());
  cloud.point_step = 16;
  cloud.row_step = cloud.point_step * cloud.width;
  cloud.is_dense = true;
  cloud.fields = {{"x", 0, PointField::FLOAT32, 1}, {"y", 4, PointField::FLOAT32, 1}, {"z", 8, PointField::FLOAT32, 1},
                  {"rgb", 12, PointField::FLOAT32, 1}};
  cloud.data.resize(points.size() * 16);
  for (std::size_t i = 0; i < points.size(); ++i) {
    std::uint8_t* p = cloud.data.data() + i * 16;
    std::memcpy(p, points[i].data(), 12);
    const auto& c = i < colors.size() ? colors[i] : std::array<std::uint8_t, 3>{180, 180, 180};
    const std::uint32_t rgb = (std::uint32_t{c[0]} << 16) | (std::uint32_t{c[1]} << 8) | c[2];
    std::memcpy(p + 12, &rgb, 4);
  }
  return cloud;
}

}  // namespace srf_point_cloud_reconstruction
