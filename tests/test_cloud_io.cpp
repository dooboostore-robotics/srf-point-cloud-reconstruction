// read_cloud · make_cloud: what make_cloud packs, read_cloud gets back (points and colors), and a cloud without x · y · z is refused
#include <array>
#include <cstdint>
#include <vector>

#include "srf_point_cloud_reconstruction/cloud_io.hpp"
#include "test_framework.hpp"

using namespace srf_point_cloud_reconstruction;

SRF_TEST(cloud_io_roundtrip) {
  const std::vector<std::array<float, 3>> points{{0.1F, -0.2F, 1.5F}, {1.0F, 2.0F, 3.0F}};
  const std::vector<std::array<std::uint8_t, 3>> colors{{255, 0, 10}, {1, 2, 3}};
  const auto cloud = make_cloud(points, colors, "map", 4.5);
  CHECK(cloud.header.frame_id == "map");
  CHECK(cloud.width == 2 && cloud.data.size() == 32);
  std::vector<std::array<float, 3>> p;
  std::vector<std::array<std::uint8_t, 3>> c;
  CHECK(read_cloud(cloud, p, c));
  CHECK(p == points);
  CHECK(c == colors);
  auto broken = cloud;
  broken.fields.erase(broken.fields.begin());  // no x
  CHECK(!read_cloud(broken, p, c));
}
