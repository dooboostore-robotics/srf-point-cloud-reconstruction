// ESDF: 모든 칸을 다 견준 거리와 같은가 · 못 본 칸 / 빈 칸 / 물체를 가르나
#include <cmath>
#include <cstdio>
#include <random>

#include "srf_point_cloud_reconstruction/esdf.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"
#include "test_framework.hpp"

using namespace srf_point_cloud_reconstruction;

SRF_TEST(esdf_distance_matches_brute_force) {
  const std::array<int, 3> n{13, 9, 11};
  std::mt19937 rng(3);
  for (const int sites : {0, 1, 7, 200}) {
    std::vector<EsdfCell> cells(13 * 9 * 11, EsdfCell::kFree);
    for (int i = 0; i < sites; ++i) cells[rng() % cells.size()] = EsdfCell::kOccupied;
    const auto d = distance_to(cells, EsdfCell::kOccupied, n, 0.02);
    double worst = 0.0;
    for (int a = 0; a < static_cast<int>(cells.size()); ++a) {
      double best = std::numeric_limits<double>::infinity();
      for (int b = 0; b < static_cast<int>(cells.size()); ++b)
        if (cells[static_cast<std::size_t>(b)] == EsdfCell::kOccupied)
          best = std::min(best, 0.02 * std::hypot(a % 13 - b % 13, a / 13 % 9 - b / 13 % 9, a / 117 - b / 117));
      if (sites == 0) CHECK(std::isinf(d[static_cast<std::size_t>(a)]));
      else worst = std::max(worst, std::abs(best - d[static_cast<std::size_t>(a)]));
    }
    CHECK(worst < 1e-5);
  }
}

SRF_TEST(esdf_distance_gpu_matches_cpu) {
  DistanceTransform gpu("auto");
  std::printf("       거리 계산: %s\n", gpu.backend_name().c_str());
  std::mt19937 rng(5);
  for (const std::array<int, 3> n : {std::array{84, 84, 60}, {7, 1, 30}, {90, 40, 70}})
    for (const int sites : {0, 1, 500}) {
      std::vector<EsdfCell> cells(static_cast<std::size_t>(n[0] * n[1] * n[2]), EsdfCell::kFree);
      for (int i = 0; i < sites; ++i) cells[rng() % cells.size()] = EsdfCell::kOccupied;
      CHECK(gpu.distance_to(cells, EsdfCell::kOccupied, n, 0.01) == distance_to(cells, EsdfCell::kOccupied, n, 0.01));
    }
}

SRF_TEST(esdf_drops_only_small_pieces_that_float_in_seen_space) {
  using srf_point_cloud_reconstruction::EsdfCell;
  const std::array<int, 3> size{20, 20, 20};
  std::vector<EsdfCell> cells(8000, EsdfCell::kFree);
  const auto at = [&](std::size_t x, std::size_t y, std::size_t z) -> EsdfCell& { return cells[x + 20 * (y + 20 * z)]; };
  at(3, 3, 3) = at(4, 4, 4) = EsdfCell::kOccupied;  // 모서리로만 이어진 두 칸: 떠 있다
  at(10, 3, 3) = EsdfCell::kOccupied, at(11, 3, 3) = EsdfCell::kUnobserved;  // 뒤를 못 봤다
  at(0, 10, 10) = EsdfCell::kOccupied;                                       // 상자 끝
  for (std::size_t z = 5; z < 15; ++z) at(15, 15, z) = EsdfCell::kOccupied;  // 막대 10 칸
  srf_point_cloud_reconstruction::drop_floating(cells, size, 10);
  CHECK(at(3, 3, 3) == EsdfCell::kFree && at(4, 4, 4) == EsdfCell::kFree);
  CHECK(at(10, 3, 3) == EsdfCell::kOccupied && at(0, 10, 10) == EsdfCell::kOccupied);
  CHECK(at(15, 15, 5) == EsdfCell::kOccupied && at(15, 15, 14) == EsdfCell::kOccupied);
}

SRF_TEST(esdf_cells_tell_unseen_from_free) {
  TsdfOptions options;
  options.device = "cpu";
  TsdfMap map(options);
  map.carve_free_space(true);
  std::vector<std::array<float, 3>> wall;  // 카메라 앞 0.6 m 의 벽 (z 앞)
  for (int i = -60; i <= 60; ++i)
    for (int j = -60; j <= 60; ++j) wall.push_back({static_cast<float>(i) * 0.005F, static_cast<float>(j) * 0.005F, 0.6F});
  for (int k = 0; k < 3; ++k) map.integrate(wall, {}, {}, 0.2 * k);
  const auto voxels = map.voxels();
  const EsdfBox box{{0, 0, 0}, {1, 1, 90}};
  const auto cells = label_cells(voxels, *map.free_space(), box);
  CHECK(cells[30] == EsdfCell::kFree);         // 카메라와 벽 사이
  CHECK(cells[61] == EsdfCell::kOccupied);     // 벽 바로 뒤
  CHECK(cells[80] == EsdfCell::kUnobserved);   // 벽에 가린 곳
  const EsdfBox offset{{-13, -9, 21}, {30, 25, 70}};  // 블록 경계에 안 맞는 상자 · 음수 칸: 지도에서 곧장 읽어도 같다
  CHECK(label_cells(map, offset, voxels.min_weight) == label_cells(voxels, *map.free_space(), offset));
  const auto d = distance_to(cells, EsdfCell::kOccupied, box.size, 0.01);
  CHECK(std::abs(d[30] - 0.30F) < 0.015F);
}
