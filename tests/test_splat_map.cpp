// Splats: first splats from colored points and from a TSDF mesh, the standard 3DGS .ply round trip, and training that says it does not exist
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "srf_point_cloud_reconstruction/splat_map.hpp"
#include "test_framework.hpp"

namespace {
using namespace srf_point_cloud_reconstruction;

struct TemporaryFolder {
  std::filesystem::path path = std::filesystem::temp_directory_path() / ("srf_splats_" + std::to_string(reinterpret_cast<std::uintptr_t>(this)));
  TemporaryFolder() { std::filesystem::create_directories(path); }
  ~TemporaryFolder() { std::filesystem::remove_all(path); }
  [[nodiscard]] std::string file(const char* name) const { return (path / name).string(); }
};

bool same(const Splats& a, const Splats& b) {
  return a.sh_degree == b.sh_degree && a.positions == b.positions && a.scales == b.scales && a.rotations == b.rotations && a.opacities == b.opacities && a.harmonics == b.harmonics;
}

Splats sample(int degree, std::size_t count) {  // every value different, so that swapped columns show
  Splats s;
  s.sh_degree = degree;
  float v = 0.25F;
  const auto next = [&] { return v += 0.37F; };
  for (std::size_t i = 0; i < count; ++i) {
    s.positions.push_back({next(), next(), next()});
    s.scales.push_back({-next(), -next(), -next()});
    s.rotations.push_back({next(), next(), next(), next()});
    s.opacities.push_back(next());
    for (std::size_t c = 0; c < s.harmonics_per_splat(); ++c) s.harmonics.push_back(next());
  }
  return s;
}

// Direction of the thin axis (z) after the splat's rotation
std::array<float, 3> thin_axis(const std::array<float, 4>& q) {
  return {2 * (q[1] * q[3] + q[0] * q[2]), 2 * (q[2] * q[3] - q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])};
}
}  // namespace

SRF_TEST(first_splats_take_place_color_and_spacing_from_the_points) {
  TsdfSurface points;
  for (int x = 0; x < 20; ++x)
    for (int y = 0; y < 20; ++y) points.positions.push_back({static_cast<float>(x) * 0.02F, static_cast<float>(y) * 0.02F, 1.0F}), points.colors.push_back({255, 0, 51});
  points.positions.push_back({std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F}), points.colors.push_back({1, 1, 1});
  const Splats splats = initial_splats(points);
  CHECK_EQ(std::size_t{400}, splats.size());  // the NaN point is left out
  CHECK_EQ(0, splats.sh_degree);
  CHECK(std::equal(splats.positions.begin(), splats.positions.end(), points.positions.begin()));
  const std::size_t middle = 10 * 20 + 10;
  for (const float s : splats.scales[middle]) CHECK_NEAR(0.02, std::exp(s), 1e-4);
  CHECK_NEAR(0.1, 1.0 / (1.0 + std::exp(-splats.opacities[middle])), 1e-5);
  const std::array<double, 3> color{1.0, 0.0, 0.2};
  for (std::size_t c = 0; c < 3; ++c) CHECK_NEAR(color[c], 0.5 + 0.28209479 * splats.harmonics[middle * 3 + c], 1e-5);
  points.colors.pop_back();
  CHECK_THROWS_AS(static_cast<void>(initial_splats(points)), std::invalid_argument);
}

SRF_TEST(first_splat_spacing_matches_brute_force_and_survives_odd_points) {
  TsdfSurface points;
  unsigned seed = 7;
  const auto random = [&] { return static_cast<float>((seed = seed * 1103515245U + 12345U) >> 16 & 0x7FFF) / 32768.0F; };
  for (int i = 0; i < 500; ++i) points.positions.push_back({random(), random() * 0.3F, i % 3 == 0 ? 0.5F : random()});
  points.colors.resize(points.positions.size());
  const Splats splats = initial_splats(points);
  for (std::size_t i = 0; i < points.positions.size(); ++i) {
    std::vector<float> squared;
    for (std::size_t j = 0; j < points.positions.size(); ++j) {
      float sum = 0.0F;
      for (std::size_t k = 0; k < 3; ++k) sum += (points.positions[i][k] - points.positions[j][k]) * (points.positions[i][k] - points.positions[j][k]);
      if (i != j) squared.push_back(sum);
    }
    std::partial_sort(squared.begin(), squared.begin() + 3, squared.end());
    CHECK_NEAR(std::sqrt((squared[0] + squared[1] + squared[2]) / 3.0F), std::exp(splats.scales[i][0]), 1e-4);
  }
  CHECK_EQ(std::size_t{0}, initial_splats(TsdfSurface{}).size());
  const TsdfSurface one{{{1.0F, 2.0F, 3.0F}}, {{1, 2, 3}}};
  const TsdfSurface twins{std::vector<std::array<float, 3>>(5, {1.0F, 2.0F, 3.0F}), std::vector<std::array<std::uint8_t, 3>>(5)};
  for (const auto& odd : {one, twins})
    for (const auto& s : initial_splats(odd).scales) CHECK(std::isfinite(s[0]) && std::exp(s[0]) <= 0.0101F);
}

SRF_TEST(first_splats_from_a_mesh_lie_flat_on_it_and_skip_filled_holes) {
  TsdfMesh mesh;
  const float h = std::sqrt(0.5F);
  const std::vector<std::array<float, 3>> normals{{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {0, -1, 0}, {h, 0, -h}, {0, 1, 0}};
  for (std::size_t i = 0; i < normals.size(); ++i) mesh.positions.push_back({static_cast<float>(i) * 0.1F, static_cast<float>(i % 2) * 0.1F, 0.0F}), mesh.colors.push_back({9, 9, 9});
  mesh.normals = normals;
  mesh.triangles = {{0, 1, 2}, {2, 3, 4}, {3, 4, 5}};
  mesh.filled = 1;  // vertex 5 belongs to the filled triangle only
  const Splats splats = initial_splats(mesh);
  CHECK_EQ(std::size_t{5}, splats.size());
  for (std::size_t i = 0; i < splats.size(); ++i) {
    const auto axis = thin_axis(splats.rotations[i]);
    for (std::size_t k = 0; k < 3; ++k) CHECK_NEAR(normals[i][k], axis[k], 1e-5);
    CHECK_NEAR(0.1, std::exp(splats.scales[i][2] - splats.scales[i][0]), 1e-5);
    CHECK_EQ(splats.scales[i][0], splats.scales[i][1]);
  }
}

SRF_TEST(splats_come_back_from_the_ply_bit_for_bit) {
  const TemporaryFolder folder;
  const std::string path = folder.file("splats.ply");
  for (int degree = 0; degree <= 3; ++degree) {
    Splats splats = sample(degree, 7), back;
    splats.opacities[0] = 40.0F;  // an opacity that rounds to 1: the logit itself has to survive
    CHECK(write_splats(path, splats) && read_splats(path, back) && same(splats, back));
    CHECK(!std::filesystem::exists(path + ".tmp"));
  }
  Splats back = sample(0, 2);
  CHECK(write_splats(path, Splats{}) && read_splats(path, back) && back.size() == 0);
  Splats uneven = sample(1, 3);
  uneven.opacities.pop_back();
  CHECK(!write_splats(path, uneven));
  CHECK(read_splats(path, back));  // the file before it is still there
  CHECK(!write_splats(folder.file("none/splats.ply"), sample(0, 1)));
}

SRF_TEST(splat_ply_of_other_tools_is_read_by_name_and_broken_ones_are_refused) {
  const TemporaryFolder folder;
  const std::string path = folder.file("other.ply");
  const auto put = [&](const std::string& header, std::size_t floats, std::size_t extra = 0) {
    std::ofstream file(path, std::ios::binary);
    file << header;
    if (extra != 0) file.write("abc", static_cast<std::streamsize>(extra));
    for (std::size_t i = 1; i <= floats; ++i) {
      const auto v = static_cast<float>(i);
      file.write(reinterpret_cast<const char*>(&v), sizeof(v));
    }
  };
  const std::string head = "ply\r\nformat binary_little_endian 1.0\ncomment made elsewhere\nelement vertex ";
  const std::string body = "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float opacity\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nproperty float x\nproperty float y\n";
  const std::string z = "property float z\n", end = "end_header\n";
  Splats splats;
  put(head + "1\nproperty uchar tag\n" + body + z + end, 14, 1);  // another order, an unknown column, no normals
  CHECK(read_splats(path, splats) && splats.size() == 1 && splats.sh_degree == 0);
  CHECK((splats.rotations[0] == std::array<float, 4>{1, 2, 3, 4}) && (splats.scales[0] == std::array<float, 3>{5, 6, 7}) && splats.opacities[0] == 8.0F);
  CHECK((splats.harmonics == std::vector<float>{9, 10, 11}) && (splats.positions[0] == std::array<float, 3>{12, 13, 14}));

  const auto refused = [&] { return !read_splats(path, splats) && splats.size() == 1; };  // and what was there stays
  put(head + "2\n" + body + z + end, 14);  // one splat short
  CHECK(refused());
  put(head + "999999999999999\n" + body + z + end, 14);  // a count no file could hold
  CHECK(refused());
  put(head + "1\n" + body + end, 14);  // no z
  CHECK(refused());
  put(head + "1\n" + body + z + "property float f_rest_0\n" + end, 15);  // not a whole harmonics degree
  CHECK(refused());
  put(head + "1\n" + body + z, 14);  // header never ends
  CHECK(refused());
  put("ply\nformat ascii 1.0\nelement vertex 1\n" + body + z + end, 14);
  CHECK(refused());
  CHECK(!read_splats(folder.file("missing.ply"), splats));
}

SRF_TEST(splat_training_says_that_it_does_not_exist_yet) {
  std::string message;
  try {
    static_cast<void>(SplatTrainer().train(sample(0, 1), {SplatPhoto{}}));
  } catch (const std::logic_error& error) {
    message = error.what();
  }
  CHECK(message.find("아직 없다") != std::string::npos);
}
