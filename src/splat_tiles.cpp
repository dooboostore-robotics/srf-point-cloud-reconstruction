#include "splat_render.hpp"

namespace srf_point_cloud_reconstruction::splat {

void Tiles::arrange(const std::vector<Bounds>& bounds, int width, int height) {
  across = (width + kTile - 1) / kTile, down = (height + kTile - 1) / kTile;
  const std::size_t tiles = static_cast<std::size_t>(across) * down;
  begin.assign(tiles + 1, 0);
  owned.assign(bounds.size() + 1, 0);
  order_.clear();
  for (std::size_t i = 0; i < bounds.size(); ++i) {
    const Bounds& b = bounds[i];
    owned[i + 1] = owned[i];
    if (b.x0 > b.x1) continue;
    order_.push_back(static_cast<std::uint32_t>(i));
    owned[i + 1] += static_cast<std::uint32_t>((b.x1 - b.x0 + 1) * (b.y1 - b.y0 + 1));
    for (int y = b.y0; y <= b.y1; ++y)
      for (int x = b.x0; x <= b.x1; ++x) ++begin[static_cast<std::size_t>(y) * across + x + 1];
  }
  for (std::size_t t = 0; t < tiles; ++t) begin[t + 1] += begin[t];
  // 깊이 차례 (가까운 것부터, 같으면 번호 차례): 양수 float 는 비트를 정수로 읽어도 차례가 같다
  swap_.resize(order_.size());
  for (int shift = 0; shift < 33; shift += 11) {
    std::array<std::uint32_t, 2049> count{};
    const auto digit = [&](std::uint32_t i) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &bounds[i].depth, sizeof(bits));
      return bits >> shift & 2047U;
    };
    for (const std::uint32_t i : order_) ++count[digit(i) + 1];
    for (std::size_t d = 0; d < 2048; ++d) count[d + 1] += count[d];
    for (const std::uint32_t i : order_) swap_[count[digit(i)]++] = i;
    std::swap(order_, swap_);
  }
  entries.resize(begin.back());
  where.resize(begin.back());
  cursor_.assign(begin.begin(), begin.end() - 1);
  for (const std::uint32_t i : order_) {
    const Bounds& b = bounds[i];
    std::uint32_t own = owned[i];
    for (int y = b.y0; y <= b.y1; ++y)
      for (int x = b.x0; x <= b.x1; ++x) {
        const std::uint32_t at = cursor_[static_cast<std::size_t>(y) * across + x]++;
        entries[at] = i;
        where[own++] = at;
      }
  }
}

}  // namespace srf_point_cloud_reconstruction::splat
