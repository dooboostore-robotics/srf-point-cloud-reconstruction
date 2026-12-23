#include "srf_point_cloud_reconstruction/esdf.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace srf_point_cloud_reconstruction {

std::vector<EsdfCell> label_cells(const TsdfVoxels& voxels, const FreeSpace& space, const EsdfBox& box) {
  std::vector<EsdfCell> out(box.count(), EsdfCell::kUnobserved);
  const double ratio = voxels.voxel_size / space.cell();
  const auto coarse = [&](int i) { return static_cast<int>(std::floor((i + 0.5) * ratio)); };
  std::size_t at = 0;
  for (int z = 0; z < box.size[2]; ++z)
    for (int y = 0; y < box.size[1]; ++y)
      for (int x = 0; x < box.size[0]; ++x, ++at) {
        const int cx = box.low[0] + x, cy = box.low[1] + y, cz = box.low[2] + z;
        if (const float* v = voxels.at(cx, cy, cz)) out[at] = v[0] < 0.0F ? EsdfCell::kOccupied : EsdfCell::kFree;
        else if (space.free(coarse(cx), coarse(cy), coarse(cz))) out[at] = EsdfCell::kFree;
      }
  return out;
}

std::vector<EsdfCell> label_cells(const TsdfMap& map, const EsdfBox& box, float min_weight) {
  constexpr int kB = TsdfVoxels::kBlock;
  const auto floor_block = [](int cell) { return cell >= 0 ? cell / kB : -((kB - 1 - cell) / kB); };
  std::vector<TsdfMap::Block> blocks;
  for (int z = floor_block(box.low[2]); z <= floor_block(box.low[2] + box.size[2] - 1); ++z)
    for (int y = floor_block(box.low[1]); y <= floor_block(box.low[1] + box.size[1] - 1); ++y)
      for (int x = floor_block(box.low[0]); x <= floor_block(box.low[0] + box.size[0] - 1); ++x) blocks.push_back({x, y, z});
  auto voxels = map.voxels(blocks);
  voxels.min_weight = min_weight;
  const FreeSpace none(2.0 * map.options().voxel_size);
  return label_cells(voxels, map.observed_space() != nullptr ? *map.observed_space() : none, box);
}

void drop_floating(std::vector<EsdfCell>& cells, const std::array<int, 3>& size, std::size_t smallest) {
  const std::size_t nx = static_cast<std::size_t>(size[0]), ny = static_cast<std::size_t>(size[1]);
  std::vector<bool> visited(cells.size(), false);
  std::vector<std::size_t> piece;
  for (std::size_t first = 0; first < cells.size(); ++first) {
    if (visited[first] || cells[first] != EsdfCell::kOccupied) continue;
    piece.assign(1, first), visited[first] = true;
    bool floats = true;
    for (std::size_t k = 0; k < piece.size(); ++k) {
      const int x = static_cast<int>(piece[k] % nx), y = static_cast<int>(piece[k] / nx % ny), z = static_cast<int>(piece[k] / nx / ny);
      for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            if (x + dx < 0 || y + dy < 0 || z + dz < 0 || x + dx >= size[0] || y + dy >= size[1] || z + dz >= size[2]) {
              floats = false;
              continue;
            }
            const std::size_t i = static_cast<std::size_t>(x + dx) + nx * (static_cast<std::size_t>(y + dy) + ny * static_cast<std::size_t>(z + dz));
            if (cells[i] == EsdfCell::kUnobserved) floats = false;
            if (cells[i] == EsdfCell::kOccupied && !visited[i]) visited[i] = true, piece.push_back(i);
          }
    }
    if (floats && piece.size() < smallest)
      for (const auto i : piece) cells[i] = EsdfCell::kFree;
  }
}

std::vector<float> distance_to(const std::vector<EsdfCell>& cells, EsdfCell site, const std::array<int, 3>& size, double voxel_size) {
  constexpr float kFar = std::numeric_limits<float>::infinity();
  std::vector<float> out(cells.size());
  std::transform(cells.begin(), cells.end(), out.begin(), [&](EsdfCell c) { return c == site ? 0.0F : kFar; });
  const std::array<std::size_t, 3> n{static_cast<std::size_t>(size[0]), static_cast<std::size_t>(size[1]), static_cast<std::size_t>(size[2])}, step{1, n[0], n[0] * n[1]};
  const std::size_t longest = std::max({n[0], n[1], n[2]});
  std::vector<float> line(longest), from(longest + 1);
  std::vector<std::size_t> apex(longest);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::size_t a = (axis + 1) % 3, b = (axis + 2) % 3;
    for (std::size_t j = 0; j < n[b]; ++j)
      for (std::size_t i = 0; i < n[a]; ++i) {
        float* const row = out.data() + i * step[a] + j * step[b];
        // 포물선들의 아래 껍질: apex[k] 의 포물선이 from[k] 부터 가장 낮다
        std::size_t count = 0;
        for (std::size_t q = 0; q < n[axis]; ++q) {
          line[q] = row[q * step[axis]];
          if (line[q] == kFar) continue;
          float s = -kFar;
          for (; count > 0; --count) {
            const std::size_t p = apex[count - 1];
            const float fq = static_cast<float>(q), fp = static_cast<float>(p);
            s = ((line[q] + fq * fq) - (line[p] + fp * fp)) / (2.0F * (fq - fp));
            if (s > from[count - 1]) break;
          }
          if (count == 0) s = -kFar;
          apex[count] = q, from[count] = s, ++count;
        }
        if (count == 0) continue;
        for (std::size_t q = 0, k = 0; q < n[axis]; ++q) {
          while (k + 1 < count && from[k + 1] < static_cast<float>(q)) ++k;
          const float d = static_cast<float>(q) - static_cast<float>(apex[k]);
          row[q * step[axis]] = d * d + line[apex[k]];
        }
      }
  }
  for (float& d : out) d = std::sqrt(d) * static_cast<float>(voxel_size);
  return out;
}

}  // namespace srf_point_cloud_reconstruction
