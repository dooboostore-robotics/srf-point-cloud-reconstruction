#pragma once
// 빔 · 표면 · 모름 (Curless & Levoy 1996 의 부피 구멍 메우기, space carving): 광선이 지나가 비었다고 본 칸을 성기게 (TSDF 칸의 2 배) 쌓아 둔다.
//   TSDF 는 표면 둘레만 갖고 있어 "비었다" 와 "못 봤다" 를 못 가른다. closed_mesh 는 비었다고 본 곳의 경계를 모두 면으로 만든다 → 구멍 크기와 상관없이 다 닫히고, 카메라가 비었다고 본 곳은 막지 않는다
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "srf_engine/msgs.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"

namespace srf_point_cloud_reconstruction {

namespace tsdf {
struct TsdfFrame;
}

class FreeSpace {
 public:
  explicit FreeSpace(double cell) : cell_(cell) {}
  // 한 장: 칸을 화면에 비춰, 그 방향 둘레 3x3 의 가장 가까운 측정보다 margin 넘게 앞이면 비었다 (range 까지만). frame 은 TsdfMap 이 만든 방향 격자.
  //   margin: 표면을 쌓는 거리 (surface_range) 안의 측정은 truncation 의 3/4 (TSDF 가 재는 띠 안에서 이어진다), 먼 측정은 truncation + 깊이 잡음 3σ
  void carve(const tsdf::TsdfFrame& frame, const srf_engine::msgs::Vector3& camera, double range, double surface_range);
  // 두 장 넘게 비었다고 봤나 (한 장은 튀는 깊이일 수 있다)
  [[nodiscard]] bool free(int x, int y, int z) const;
  [[nodiscard]] double cell() const { return cell_; }
  // center 에서 radius (m) 보다 먼 블록을 잊는다
  void clear_outside_radius(const srf_engine::msgs::Vector3& center, double radius);
  // 쌓은 블록을 담는 상자 (m) 로 low · high 를 넓힌다
  void extend(std::array<double, 3>& low, std::array<double, 3>& high) const;

 private:
  static constexpr int kBlock = 8;
  using Block = std::array<std::uint8_t, kBlock * kBlock * kBlock>;  // 비었다고 본 장 수 (255 에서 멈춘다)
  double cell_;
  std::unordered_map<std::uint64_t, Block> blocks_;
};

// 구멍을 다 채운 메시: 비었다고 본 부피의 겉면 가운데 방 안에서 보이는 것 (못 본 천장 · 벽 바깥을 막는 면은 뺀다: 위에서 볼 때 방이 안 보인다). 본 표면은 TSDF 의 0 을 지나는 자리 그대로, 못 본 곳과의 경계는 덮은 면 (TsdfMesh::filled, triangles 끝쪽).
//   범위는 TSDF 블록과 비었다고 본 곳을 담는 상자이고 그 밖은 모름으로 닫는다. 덮은 면의 색은 둘레의 본 색에서 번지게 한다 (라플라스 보간)
//   shortcut: 상자를 칸마다 1 바이트로 편다, 4 억 칸 (1 cm 로 약 7 × 7 × 8 m) 을 넘으면 빈 메시 — 1 cm 로 큰 방을 닫게 되면 블록마다
TsdfMesh closed_mesh(const TsdfVoxels& voxels, const FreeSpace& space, int smooth, double lambda, double mu);

}  // namespace srf_point_cloud_reconstruction
