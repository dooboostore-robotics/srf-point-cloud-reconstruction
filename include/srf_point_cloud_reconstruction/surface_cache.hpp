#pragma once
// 다듬은 표면을 블록마다 갖고 있다가 바뀐 블록과 그 둘레만 다시 뽑고 다듬는다: 큰 방에서도 한 번의 시간이 방이 아니라 화각만큼이다.
//   다듬기 (Taubin 10 번) 는 이웃을 타고 번진다: 바뀐 블록에서 한 겹 (8 칸) 밖까지 새로 쓰고, 그 답이 맞도록 한 겹 더 밖까지 넣고 다듬는다
#include <array>
#include <cstdint>
#include <map>

#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace srf_point_cloud_reconstruction {

inline constexpr int kRedoRings = 1;     // 바뀐 블록 둘레로 새로 쓰는 겹
inline constexpr int kContextRings = 2;  // 그 답을 위해 넣는 겹

class SurfaceCache {
 public:
  // map 의 다듬은 표면 (smooth_surface 와 같은 값). 지난번과 같은 map · 같은 값이면 바뀐 곳만 다시
  [[nodiscard]] TsdfSurface update(const TsdfMap& map, int smooth, double lambda, double mu);
  void clear() { blocks_.clear(), revision_ = 0; }  // 지도를 바꿨다

 private:
  std::map<std::array<int, 3>, TsdfSurface> blocks_;
  std::uint64_t revision_ = 0;
  int smooth_ = 0;
  double lambda_ = 0.0, mu_ = 0.0;
};

}  // namespace srf_point_cloud_reconstruction
