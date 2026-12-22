#include "srf_point_cloud_reconstruction/surface_cache.hpp"

#include <cmath>
#include <set>

#include "srf_point_cloud_reconstruction/surface_mesher.hpp"

namespace srf_point_cloud_reconstruction {

TsdfSurface SurfaceCache::update(const TsdfMap& map, int smooth, double lambda, double mu) {
  const bool whole = revision_ == 0 || revision_ > map.revision() || smooth != smooth_ || lambda != lambda_ || mu != mu_;
  const double size = map.options().voxel_size * TsdfVoxels::kBlock;
  const auto block_at = [size](const std::array<float, 3>& p) {
    return std::array<int, 3>{static_cast<int>(std::floor(p[0] / size)), static_cast<int>(std::floor(p[1] / size)), static_cast<int>(std::floor(p[2] / size))};
  };
  TsdfSurface part;
  std::set<std::array<int, 3>> redo;
  if (whole) {
    blocks_.clear();
    part = map.surface();
  } else {
    const auto changed = map.changed_since(revision_);
    for (const auto& b : dilate(changed, kRedoRings)) redo.insert(b), blocks_.erase(b);
    part = map.surface(dilate(changed, kContextRings));
  }
  std::vector<std::array<int, 3>> owners;  // 다듬기 전의 자리로 나눈다: 다듬으며 블록 경계를 넘어도 임자가 바뀌지 않는다
  owners.reserve(part.positions.size());
  for (const auto& p : part.positions) owners.push_back(block_at(p));
  smooth_surface(part, map.options().voxel_size, smooth, lambda, mu);
  for (std::size_t i = 0; i < owners.size(); ++i) {
    if (!whole && redo.count(owners[i]) == 0) continue;
    auto& block = blocks_[owners[i]];
    block.positions.push_back(part.positions[i]), block.colors.push_back(part.colors[i]);
  }
  revision_ = map.revision(), smooth_ = smooth, lambda_ = lambda, mu_ = mu;
  TsdfSurface out;
  std::size_t count = 0;
  for (const auto& [at, block] : blocks_) count += block.positions.size();
  out.positions.reserve(count), out.colors.reserve(count);
  for (const auto& [at, block] : blocks_) out.positions.insert(out.positions.end(), block.positions.begin(), block.positions.end()), out.colors.insert(out.colors.end(), block.colors.begin(), block.colors.end());
  return out;
}

}  // namespace srf_point_cloud_reconstruction
