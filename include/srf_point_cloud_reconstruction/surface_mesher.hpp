#pragma once
// 표면 메시를 만드는 방법 (사용자 2026-12-16): SurfaceMesher 하나를 두고 방법마다 상속 — TsdfMap::mesh(mesher) 가 칸을 읽어 넘긴다.
//   SurfaceNetsMesher (기본): 거리 부호가 바뀌는 칸 정육면체마다 꼭짓점 하나 (0 을 지나는 모서리 자리의 평균), 이웃끼리 네모 — 부드럽고 삼각형이 적다.
//   MarchingCubesMesher: 0 을 지나는 모서리마다 꼭짓점, 정육면체 안을 그 꼭짓점들로 덮는다 — 모서리에 딱 맞고 각지다.
//   make_surface_mesher("surface_nets" | "marching_cubes") 로 이름에서 만든다 (노드 매개변수 mesher)
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace srf_point_cloud_reconstruction {

// 메시를 만들 TSDF 칸 (읽기 전용). 칸 값 배치는 백엔드 그대로: [0] 거리 (m, 안쪽 −) · [1] 가중치 · [2..4] 칸 안 측정점 평균 · [5..7] 색 (모르면 음수) · [8] 모습 가중치
struct TsdfVoxels {
  static constexpr int kBlock = 8;
  static constexpr int kBlockVoxels = kBlock * kBlock * kBlock;
  static constexpr int kFloats = 9;
  float voxel_size = 0.01F;
  float min_weight = 2.0F;    // 이보다 덜 본 칸은 없는 것으로
  float show_samples = 2.0F;  // 정육면체 칸들의 모습 가중치가 이만큼 안 되면 (꿰뚫어 봐 숨은 표면) 그리지 않는다
  std::vector<std::array<int, 3>> blocks;  // 블록 번호 (칸 번호 / kBlock)
  std::vector<float> data;                 // blocks 순서대로 블록마다 kBlockVoxels × kFloats
  // 칸 (전체 번호) 의 값 — 없거나 덜 본 칸은 nullptr
  [[nodiscard]] const float* at(int x, int y, int z) const;
  void index();  // blocks 를 다 채운 뒤 한 번 (at 이 쓴다)

 private:
  std::unordered_map<std::uint64_t, std::size_t> where_;
};

class SurfaceMesher {
 public:
  virtual ~SurfaceMesher() = default;
  [[nodiscard]] virtual std::string name() const = 0;
  // 칸 → 메시 (꼭짓점 색 · 법선 = 빈 쪽, 삼각형 앞면이 빈 쪽)
  [[nodiscard]] virtual TsdfMesh extract(const TsdfVoxels& voxels) const = 0;
};

class SurfaceNetsMesher : public SurfaceMesher {
 public:
  [[nodiscard]] std::string name() const override { return "surface_nets"; }
  [[nodiscard]] TsdfMesh extract(const TsdfVoxels& voxels) const override;
};

class MarchingCubesMesher : public SurfaceMesher {
 public:
  [[nodiscard]] std::string name() const override { return "marching_cubes"; }
  [[nodiscard]] TsdfMesh extract(const TsdfVoxels& voxels) const override;
};

// "surface_nets" · "marching_cubes" → 그 방법, 모르는 이름은 nullptr
std::unique_ptr<SurfaceMesher> make_surface_mesher(const std::string& name);
// 꼭짓점 법선을 붙은 삼각형 법선의 (넓이) 합으로 다시 구한다 (삼각형 앞면이 빈 쪽)
void recompute_normals(TsdfMesh& mesh);

}  // namespace srf_point_cloud_reconstruction
