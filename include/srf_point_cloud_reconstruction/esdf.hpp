#pragma once
// ESDF (nvblox 의 이름): 칸마다 가장 가까운 물체까지의 거리. 팔 둘레처럼 정한 상자만 칸을 펴서 센다.
//   칸은 셋으로 가른다: TSDF 가 잰 칸 (물체 · 빔) → FreeSpace 가 비었다고 본 칸 → 나머지는 못 본 칸. closed_mesh 처럼 구멍을 메우지 않는다 (지어낸 면을 피하거나 믿게 된다)
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "srf_point_cloud_reconstruction/free_space.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"

namespace srf_point_cloud_reconstruction {

enum class EsdfCell : std::uint8_t { kUnobserved, kFree, kOccupied };

struct EsdfBox {  // 칸 번호 (TSDF 와 같은 격자): low 부터 size 개씩
  std::array<int, 3> low{}, size{};
  [[nodiscard]] std::size_t count() const { return static_cast<std::size_t>(size[0]) * static_cast<std::size_t>(size[1]) * static_cast<std::size_t>(size[2]); }
};

// 상자 안 칸들 (x 가 먼저)
[[nodiscard]] std::vector<EsdfCell> label_cells(const TsdfVoxels& voxels, const FreeSpace& space, const EsdfBox& box);
// 지도에서 곧장: 상자에 걸친 블록만 읽는다. min_weight: 이보다 덜 잰 칸은 재지 않은 것으로 (표면을 그릴 때의 하한과 따로 둔다). carve_free_space 가 꺼져 있으면 잰 칸 밖은 다 못 본 칸이다
[[nodiscard]] std::vector<EsdfCell> label_cells(const TsdfMap& map, const EsdfBox& box, float min_weight);
// 떠 있는 작은 물체 조각을 빈 칸으로 (깊이 카메라의 헛것 — 한 번 잘못 맞춘 점): 26 이웃으로 이어진 것이 smallest 칸보다 작고, 닿은 이웃이 모두 비었다고 본 칸일 때만.
//   못 본 칸 · 상자 끝에 닿은 조각은 남긴다 (더 큰 물체의 보인 끝일 수 있다)
void drop_floating(std::vector<EsdfCell>& cells, const std::array<int, 3>& size, std::size_t smallest);

// 칸 가운데에서 가장 가까운 site 칸의 가운데까지 (m, 그 칸이면 0). 상자 안에 site 가 없으면 무한대. 정확한 유클리드 거리 (Felzenszwalb · Huttenlocher 2012, 축마다 한 번)
[[nodiscard]] std::vector<float> distance_to(const std::vector<EsdfCell>& cells, EsdfCell site, const std::array<int, 3>& size, double voxel_size);

// distance_to 를 GPU (OpenCL) 로 — 답은 CPU 와 똑같다. device: auto (cuda → gpu → mps → cpu) · cuda · gpu · mps · cpu, 못 쓰면 CPU
class DistanceTransform {
 public:
  explicit DistanceTransform(const std::string& device = "auto");
  ~DistanceTransform();
  DistanceTransform(const DistanceTransform&) = delete;
  DistanceTransform& operator=(const DistanceTransform&) = delete;
  [[nodiscard]] std::vector<float> distance_to(const std::vector<EsdfCell>& cells, EsdfCell site, const std::array<int, 3>& size, double voxel_size);
  [[nodiscard]] const std::string& backend_name() const { return name_; }

 private:
  struct OpenCl;
  std::unique_ptr<OpenCl> gpu_;  // 없으면 CPU
  std::string name_ = "cpu";
};

}  // namespace srf_point_cloud_reconstruction
