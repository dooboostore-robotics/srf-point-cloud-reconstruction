#include "srf_point_cloud_reconstruction/surface_mesher.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

#include "tsdf_backend.hpp"

namespace srf_point_cloud_reconstruction {
namespace {

std::uint64_t key_of(std::int64_t x, std::int64_t y, std::int64_t z) {
  constexpr std::int64_t kBias = 1 << 20, kMask = (1 << 21) - 1;
  return (static_cast<std::uint64_t>((x + kBias) & kMask) << 42) | (static_cast<std::uint64_t>((y + kBias) & kMask) << 21) |
         static_cast<std::uint64_t>((z + kBias) & kMask);
}

int floor_div(int v) { return v >= 0 ? v / TsdfVoxels::kBlock : -((-v + TsdfVoxels::kBlock - 1) / TsdfVoxels::kBlock); }

}  // namespace

void TsdfVoxels::index() {
  where_.clear();
  where_.reserve(blocks.size());
  for (std::size_t i = 0; i < blocks.size(); ++i) where_[key_of(blocks[i][0], blocks[i][1], blocks[i][2])] = i;
}

const float* TsdfVoxels::at(int x, int y, int z) const {
  const int bx = floor_div(x), by = floor_div(y), bz = floor_div(z);
  const auto found = where_.find(key_of(bx, by, bz));
  if (found == where_.end()) return nullptr;
  const int k = (x - bx * kBlock) + (y - by * kBlock) * kBlock + (z - bz * kBlock) * kBlock * kBlock;
  const float* v = &data[(found->second * kBlockVoxels + static_cast<std::size_t>(k)) * kFloats];
  return v[1] >= min_weight ? v : nullptr;
}

std::unique_ptr<SurfaceMesher> make_surface_mesher(const std::string& name) {
  if (name == "surface_nets") return std::make_unique<SurfaceNetsMesher>();
  if (name == "marching_cubes") return std::make_unique<MarchingCubesMesher>();
  return nullptr;
}

void recompute_normals(TsdfMesh& mesh) {
  const std::size_t n = mesh.positions.size();
  mesh.normals.resize(n, std::array<float, 3>{0, 0, 1});
  // 법선: 붙은 삼각형 법선의 (넓이) 합 — 삼각형은 앞면이 빈 쪽을 본다
  std::vector<std::array<float, 3>> normals(n, std::array<float, 3>{0, 0, 0});
  for (const auto& t : mesh.triangles) {
    const auto& a = mesh.positions[t[0]];
    const auto& b = mesh.positions[t[1]];
    const auto& c = mesh.positions[t[2]];
    const std::array<float, 3> u{b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const std::array<float, 3> f{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    for (const auto i : t)
      for (int k = 0; k < 3; ++k) normals[i][static_cast<std::size_t>(k)] += f[static_cast<std::size_t>(k)];
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto& f = normals[i];
    const float length = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    if (length > 0.0F) mesh.normals[i] = {f[0] / length, f[1] / length, f[2] / length};
  }
}

namespace {

using V3 = std::array<double, 3>;
V3 cross_of(const std::array<float, 3>& a, const std::array<float, 3>& b, const std::array<float, 3>& c) {
  const V3 u{double{b[0]} - a[0], double{b[1]} - a[1], double{b[2]} - a[2]}, v{double{c[0]} - a[0], double{c[1]} - a[1], double{c[2]} - a[2]};
  return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}
double area_of(const std::array<float, 3>& a, const std::array<float, 3>& b, const std::array<float, 3>& c) {
  const auto n = cross_of(a, b, c);
  return std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) / 2.0;
}

using Triple = std::array<std::uint32_t, 3>;
Triple sorted(Triple t) {
  std::sort(t.begin(), t.end());
  return t;
}

// 고리 하나를 넓이가 가장 작은 삼각형들로 (Barequet & Sharir 1995 — MeshLab · CGAL 의 구멍 메우기와 같은 바탕). there 에 있는 삼각형은 만들지 않는다
void triangulate_loop(TsdfMesh& mesh, const std::vector<std::uint32_t>& loop, const std::set<Triple>& there) {
  const std::size_t n = loop.size();
  std::vector<double> cost(n * n, 0.0);
  std::vector<std::size_t> split(n * n, 0);
  const auto at = [&](std::size_t i) -> const std::array<float, 3>& { return mesh.positions[loop[i]]; };
  for (std::size_t span = 2; span < n; ++span)
    for (std::size_t i = 0; i + span < n; ++i) {
      const std::size_t j = i + span;
      double best = std::numeric_limits<double>::infinity();
      for (std::size_t k = i + 1; k < j; ++k)
        if (const double c = cost[i * n + k] + cost[k * n + j] + area_of(at(i), at(k), at(j)); c < best) best = c, split[i * n + j] = k;
      cost[i * n + j] = best;
    }
  std::vector<std::pair<std::size_t, std::size_t>> todo{{0, n - 1}};
  while (!todo.empty()) {
    const auto [i, j] = todo.back();
    todo.pop_back();
    if (j < i + 2) continue;
    const std::size_t k = split[i * n + j];
    if (there.count(sorted({loop[i], loop[k], loop[j]})) == 0) mesh.triangles.push_back({loop[i], loop[k], loop[j]}), ++mesh.filled;
    todo.emplace_back(i, k), todo.emplace_back(k, j);
  }
}

}  // namespace

void fill_holes(TsdfMesh& mesh, double diameter) {
  if (diameter <= 0.0) return;
  constexpr std::size_t kMaxLoop = 1000;  // shortcut: 모서리가 이보다 많은 고리는 둔다 (넓이 최소 나누기가 n³), 더 큰 구멍을 덮게 되면 귀 자르기로
  // 1) 경계 모서리: 짝이 되는 반대 방향이 없는 것, 그 삼각형이 도는 방향으로 (한 모서리를 셋 넘게 써도 들고 나는 수가 맞아 고리가 안 끊긴다)
  std::vector<std::array<std::uint32_t, 3>> edges;  // 작은 번호 · 큰 번호 · 앞에서 뒤로 (0) / 거꾸로 (1)
  edges.reserve(mesh.triangles.size() * 3);
  for (const auto& t : mesh.triangles)
    for (std::size_t k = 0; k < 3; ++k) {
      const auto a = t[k], b = t[(k + 1) % 3];
      edges.push_back({std::min(a, b), std::max(a, b), a < b ? 0U : 1U});
    }
  std::sort(edges.begin(), edges.end());
  std::unordered_multimap<std::uint32_t, std::uint32_t> next;
  for (std::size_t i = 0, j = 0; i < edges.size(); i = j) {
    int net = 0;
    for (; j < edges.size() && edges[j][0] == edges[i][0] && edges[j][1] == edges[i][1]; ++j) net += edges[j][2] == 0U ? 1 : -1;
    for (; net > 0; --net) next.emplace(edges[i][0], edges[i][1]);
    for (; net < 0; ++net) next.emplace(edges[i][1], edges[i][0]);
  }
  // 이미 있는 삼각형 (꼭짓점 셋이 다 경계에 있는 것만): 그 자리에 또 만들지 않는다 — 한 모서리에 셋째로 붙은 삼각형은 자기 둘레가 고리가 된다
  std::set<Triple> there;
  for (const auto& t : mesh.triangles)
    if (next.count(t[0]) != 0 && next.count(t[1]) != 0 && next.count(t[2]) != 0) there.insert(sorted(t));
  // 2) 따라가 고리로: 지나온 꼭짓점에 다시 오면 그 사이가 고리 하나 (꼭짓점 하나로 맞닿은 구멍들이 갈린다)
  std::vector<std::uint32_t> path;
  std::unordered_map<std::uint32_t, std::size_t> on_path;
  const auto close = [&](std::vector<std::uint32_t> loop) {
    if (loop.size() < 3 || loop.size() > kMaxLoop) return;
    std::array<float, 3> low = mesh.positions[loop[0]], high = low;
    for (const auto i : loop)
      for (std::size_t k = 0; k < 3; ++k) low[k] = std::min(low[k], mesh.positions[i][k]), high[k] = std::max(high[k], mesh.positions[i][k]);
    double radius = 0.0;
    V3 facing{0, 0, 0}, normal{0, 0, 0};
    std::reverse(loop.begin(), loop.end());  // 덮는 면은 이웃 삼각형과 반대로 돈다 → 앞면이 같은 쪽
    for (std::size_t i = 0; i < loop.size(); ++i) {
      const auto& p = mesh.positions[loop[i]];
      radius = std::max(radius, std::hypot(p[0] - (low[0] + high[0]) / 2.0, p[1] - (low[1] + high[1]) / 2.0, p[2] - (low[2] + high[2]) / 2.0));
      const auto c = cross_of(mesh.positions[loop[0]], p, mesh.positions[loop[(i + 1) % loop.size()]]);
      for (std::size_t k = 0; k < 3; ++k) facing[k] += c[k], normal[k] += mesh.normals[loop[i]][k];
    }
    // 둘레 법선과 반대로 도는 고리는 떨어진 조각의 바깥 둘레다: 구멍이 아니다
    if (2.0 * radius < diameter && facing[0] * normal[0] + facing[1] * normal[1] + facing[2] * normal[2] > 0.0) triangulate_loop(mesh, loop, there);
  };
  while (!next.empty()) {
    path.assign(1, next.begin()->first);
    on_path = {{path[0], 0}};
    while (!path.empty()) {
      const auto step = next.find(path.back());
      if (step == next.end()) break;  // 처음 자리로 돌아와 나갈 곳이 없다
      const auto to = step->second;
      next.erase(step);
      if (const auto seen = on_path.find(to); seen != on_path.end()) {
        const auto from = seen->second;
        close({path.begin() + static_cast<std::ptrdiff_t>(from), path.end()});
        for (std::size_t i = from + 1; i < path.size(); ++i) on_path.erase(path[i]);
        path.resize(from + 1);
        continue;
      }
      on_path.emplace(to, path.size());
      path.push_back(to);
    }
  }
}

// 표면 메시 (surface nets): 꼭짓점 = 거리 부호가 바뀌는 칸 정육면체 (이웃 칸 8 개 중심) 마다 하나 — 0 을 지나는 모서리 자리의 평균.
//   이웃 칸 사이 부호가 바뀌면 그 모서리를 둘러싼 정육면체 4 개의 꼭짓점을 네모 (삼각형 둘) 로
TsdfMesh SurfaceNetsMesher::extract(const TsdfVoxels& voxels) const {
  TsdfMesh out;
  const float size = voxels.voxel_size;
  // 1) 꼭짓점: 칸 8 개 (정육면체, 가장 작은 모서리 칸 번호로 부른다) 의 거리 부호가 섞였으면 0 을 지나는 모서리 자리의 평균
  std::unordered_map<std::uint64_t, std::uint32_t> vertex_of;
  const auto cube_vertex = [&](int x, int y, int z) -> std::int64_t {
    const auto found = vertex_of.find(key_of(x, y, z));
    return found == vertex_of.end() ? -1 : static_cast<std::int64_t>(found->second);
  };
  for (std::size_t b = 0; b < voxels.blocks.size(); ++b)
    for (int k = 0; k < TsdfVoxels::kBlockVoxels; ++k) {
      const int x = voxels.blocks[b][0] * TsdfVoxels::kBlock + k % TsdfVoxels::kBlock, y = voxels.blocks[b][1] * TsdfVoxels::kBlock + (k / TsdfVoxels::kBlock) % TsdfVoxels::kBlock,
                z = voxels.blocks[b][2] * TsdfVoxels::kBlock + k / (TsdfVoxels::kBlock * TsdfVoxels::kBlock);
      std::array<const float*, 8> c{};
      bool complete = true, inside = false, outside = false;
      float seen = 0.0F;
      for (int i = 0; i < 8 && complete; ++i) {
        c[static_cast<std::size_t>(i)] = voxels.at(x + (i & 1), y + ((i >> 1) & 1), z + ((i >> 2) & 1));
        if (c[static_cast<std::size_t>(i)] == nullptr) {
          complete = false;
          break;
        }
        (c[static_cast<std::size_t>(i)][0] < 0.0F ? inside : outside) = true;
        seen = std::max(seen, c[static_cast<std::size_t>(i)][8]);
      }
      if (!complete || !inside || !outside || seen < voxels.show_samples) continue;  // 표면이 안 지난다 · 꿰뚫어 봐 숨은 모습
      float px = 0, py = 0, pz = 0, r = 0, g = 0, bl = 0, w = 0;
      int crossings = 0;
      for (int i = 0; i < 8; ++i)
        for (int axis = 0; axis < 3; ++axis) {
          const int j = i | (1 << axis);
          if (j == i) continue;
          const float a = c[static_cast<std::size_t>(i)][0], d = c[static_cast<std::size_t>(j)][0];
          if ((a < 0.0F) == (d < 0.0F)) continue;
          const float t = a / (a - d);
          px += static_cast<float>(i & 1) + (axis == 0 ? t : 0.0F);
          py += static_cast<float>((i >> 1) & 1) + (axis == 1 ? t : 0.0F);
          pz += static_cast<float>((i >> 2) & 1) + (axis == 2 ? t : 0.0F);
          ++crossings;
        }
      for (const float* v : c) {  // 색: 모습 가중치로 (꿰뚫어 본 칸의 옛 색은 덜). 색을 모르는 칸은 뺀다
        if (v[5] < 0.0F) continue;
        r += v[5] * v[8], g += v[6] * v[8], bl += v[7] * v[8], w += v[8];
      }
      float gx = 0, gy = 0, gz = 0;  // 거리 기울기 = 빈 쪽 (카메라 쪽)
      for (int i = 0; i < 8; ++i) {
        const float s = c[static_cast<std::size_t>(i)][0];
        gx += (i & 1) ? s : -s, gy += ((i >> 1) & 1) ? s : -s, gz += ((i >> 2) & 1) ? s : -s;
      }
      const float n = std::sqrt(gx * gx + gy * gy + gz * gz);
      vertex_of[key_of(x, y, z)] = static_cast<std::uint32_t>(out.positions.size());
      out.positions.push_back({(static_cast<float>(x) + 0.5F + px / static_cast<float>(crossings)) * size,
                               (static_cast<float>(y) + 0.5F + py / static_cast<float>(crossings)) * size,
                               (static_cast<float>(z) + 0.5F + pz / static_cast<float>(crossings)) * size});
      out.normals.push_back(n > 0.0F ? std::array<float, 3>{gx / n, gy / n, gz / n} : std::array<float, 3>{0, 0, 1});
      const std::array<float, 3> color = w > 0.0F ? std::array<float, 3>{r / w, g / w, bl / w} : std::array<float, 3>{tsdf::kNoColor, 0.0F, 0.0F};
      out.colors.push_back(tsdf::shown_color(color.data()));
    }
  // 2) 삼각형: 이웃 칸 사이 (축 하나) 부호가 바뀌면 그 모서리를 둘러싼 정육면체 4 개의 꼭짓점을 네모로
  for (std::size_t b = 0; b < voxels.blocks.size(); ++b)
    for (int k = 0; k < TsdfVoxels::kBlockVoxels; ++k) {
      const int x = voxels.blocks[b][0] * TsdfVoxels::kBlock + k % TsdfVoxels::kBlock, y = voxels.blocks[b][1] * TsdfVoxels::kBlock + (k / TsdfVoxels::kBlock) % TsdfVoxels::kBlock,
                z = voxels.blocks[b][2] * TsdfVoxels::kBlock + k / (TsdfVoxels::kBlock * TsdfVoxels::kBlock);
      const float* v0 = voxels.at(x, y, z);
      if (v0 == nullptr) continue;
      for (int axis = 0; axis < 3; ++axis) {
        const float* v1 = voxels.at(x + (axis == 0), y + (axis == 1), z + (axis == 2));
        if (v1 == nullptr || (v0[0] < 0.0F) == (v1[0] < 0.0F)) continue;
        const int ub = (axis + 1) % 3, uc = (axis + 2) % 3;  // 모서리를 둘러싼 두 축
        std::array<std::int64_t, 4> q{};
        bool all = true;
        for (int i = 0; i < 4 && all; ++i) {
          std::array<int, 3> p{x, y, z};
          p[static_cast<std::size_t>(ub)] -= (i == 1 || i == 2) ? 1 : 0;
          p[static_cast<std::size_t>(uc)] -= (i >= 2) ? 1 : 0;
          q[static_cast<std::size_t>(i)] = cube_vertex(p[0], p[1], p[2]);
          all = q[static_cast<std::size_t>(i)] >= 0;
        }
        if (!all) continue;
        // 앞면이 빈 쪽을 보게: v0 이 빈 쪽 (거리 +) 이면 축 반대 방향이 빈 쪽
        const bool flip = v0[0] >= 0.0F;
        const auto tri = [&](std::int64_t a, std::int64_t bb, std::int64_t cc) {
          out.triangles.push_back(flip ? std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(cc), static_cast<std::uint32_t>(bb)}
                                       : std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(bb), static_cast<std::uint32_t>(cc)});
        };
        tri(q[0], q[1], q[2]);
        tri(q[0], q[2], q[3]);
      }
    }
  return out;
}

// marching cubes: 정육면체 모서리 12 개 중 거리 0 을 지나는 것마다 꼭짓점 (이웃 정육면체와 같은 모서리는 같은 꼭짓점 — 메시가 이어진다).
//   면마다 지나는 모서리를 이어 선분 (네 개면 면 가운데 값으로 어느 모서리 둘을 잇는지 — 같은 면을 쓰는 이웃과 같게 정해 구멍이 없다),
//   선분을 이어 닫힌 고리, 고리를 부채꼴 삼각형으로. 표 (256 경우) 대신 면을 걸어 만든다. 삼각형 앞면은 거리 기울기 (빈 쪽) 로 맞춘다
TsdfMesh MarchingCubesMesher::extract(const TsdfVoxels& voxels) const {
  TsdfMesh out;
  const float size = voxels.voxel_size;
  // 정육면체 모서리 e: 모서리 칸 (bit x · y · z) a → b
  static constexpr std::array<std::array<int, 2>, 12> kEdge{{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}}};
  // 면 6 개: 모서리 칸 넷 (돌아가는 순서) · 그 사이 모서리 넷 (칸 k → k+1)
  static constexpr std::array<std::array<int, 4>, 6> kFaceCorner{{{0, 2, 6, 4}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 5, 7, 6}}};
  const auto edge_between = [](int a, int b) {
    for (int e = 0; e < 12; ++e)
      if ((kEdge[static_cast<std::size_t>(e)][0] == a && kEdge[static_cast<std::size_t>(e)][1] == b) || (kEdge[static_cast<std::size_t>(e)][0] == b && kEdge[static_cast<std::size_t>(e)][1] == a))
        return e;
    return -1;
  };
  std::array<std::array<int, 4>, 6> face_edge{};
  for (int f = 0; f < 6; ++f)
    for (int k = 0; k < 4; ++k)
      face_edge[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)] =
          edge_between(kFaceCorner[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)], kFaceCorner[static_cast<std::size_t>(f)][static_cast<std::size_t>((k + 1) % 4)]);
  std::unordered_map<std::uint64_t, std::uint32_t> vertex_of;  // (모서리 시작 칸 전체 번호, 축) → 꼭짓점
  for (std::size_t b = 0; b < voxels.blocks.size(); ++b)
    for (int k = 0; k < TsdfVoxels::kBlockVoxels; ++k) {
      const int x = voxels.blocks[b][0] * TsdfVoxels::kBlock + k % TsdfVoxels::kBlock, y = voxels.blocks[b][1] * TsdfVoxels::kBlock + (k / TsdfVoxels::kBlock) % TsdfVoxels::kBlock,
                z = voxels.blocks[b][2] * TsdfVoxels::kBlock + k / (TsdfVoxels::kBlock * TsdfVoxels::kBlock);
      std::array<const float*, 8> c{};
      bool complete = true, inside = false, outside = false;
      float seen = 0.0F;
      for (int i = 0; i < 8 && complete; ++i) {
        c[static_cast<std::size_t>(i)] = voxels.at(x + (i & 1), y + ((i >> 1) & 1), z + ((i >> 2) & 1));
        if (c[static_cast<std::size_t>(i)] == nullptr) {
          complete = false;
          break;
        }
        (c[static_cast<std::size_t>(i)][0] < 0.0F ? inside : outside) = true;
        seen = std::max(seen, c[static_cast<std::size_t>(i)][8]);
      }
      if (!complete || !inside || !outside || seen < voxels.show_samples) continue;
      const auto in = [&](int i) { return c[static_cast<std::size_t>(i)][0] < 0.0F; };
      // 모서리 꼭짓점 (지나는 모서리만)
      std::array<std::int64_t, 12> vertex{};
      vertex.fill(-1);
      for (int e = 0; e < 12; ++e) {
        const int a = kEdge[static_cast<std::size_t>(e)][0], bb = kEdge[static_cast<std::size_t>(e)][1];
        if (in(a) == in(bb)) continue;
        const int axis = (a ^ bb) == 1 ? 0 : (a ^ bb) == 2 ? 1 : 2;
        const int ax = x + (a & 1), ay = y + ((a >> 1) & 1), az = z + ((a >> 2) & 1);
        const std::uint64_t key = key_of(ax, ay, az) * 3 + static_cast<std::uint64_t>(axis);
        if (const auto found = vertex_of.find(key); found != vertex_of.end()) {
          vertex[static_cast<std::size_t>(e)] = found->second;
          continue;
        }
        const float* va = c[static_cast<std::size_t>(a)];
        const float* vb = c[static_cast<std::size_t>(bb)];
        const float t = va[0] / (va[0] - vb[0]);
        std::array<float, 3> p{(static_cast<float>(ax) + 0.5F) * size, (static_cast<float>(ay) + 0.5F) * size, (static_cast<float>(az) + 0.5F) * size};
        p[static_cast<std::size_t>(axis)] += t * size;
        const std::array<float, 3> mixed{va[5] + t * (vb[5] - va[5]), va[6] + t * (vb[6] - va[6]), va[7] + t * (vb[7] - va[7])};
        vertex_of[key] = static_cast<std::uint32_t>(out.positions.size());
        vertex[static_cast<std::size_t>(e)] = static_cast<std::int64_t>(out.positions.size());
        out.positions.push_back(p);
        out.normals.push_back({0, 0, 1});
        out.colors.push_back(tsdf::shown_color(va[5] < 0.0F ? vb + 5 : vb[5] < 0.0F ? va + 5 : mixed.data()));  // 한쪽만 색을 알면 그 색
      }
      // 면마다 선분 → 모서리 이웃 (모서리마다 둘)
      std::array<std::array<int, 2>, 12> link{};
      for (auto& l : link) l = {-1, -1};
      const auto connect = [&](int e0, int e1) {
        for (const auto& [from, to] : {std::pair{e0, e1}, std::pair{e1, e0}}) {
          auto& l = link[static_cast<std::size_t>(from)];
          (l[0] < 0 ? l[0] : l[1]) = to;
        }
      };
      for (int f = 0; f < 6; ++f) {
        const auto& corner = kFaceCorner[static_cast<std::size_t>(f)];
        const auto& edge = face_edge[static_cast<std::size_t>(f)];
        std::array<int, 4> cross{};
        int n = 0;
        for (int k2 = 0; k2 < 4; ++k2)
          if (vertex[static_cast<std::size_t>(edge[static_cast<std::size_t>(k2)])] >= 0) cross[static_cast<std::size_t>(n++)] = k2;
        if (n == 2) {
          connect(edge[static_cast<std::size_t>(cross[0])], edge[static_cast<std::size_t>(cross[1])]);
        } else if (n == 4) {  // 갈림 면: 면 가운데 (네 칸 평균) 와 부호가 다른 모서리 칸들을 잘라 낸다
          float mean = 0.0F;
          for (const int i : corner) mean += c[static_cast<std::size_t>(i)][0];
          const bool center_in = mean < 0.0F;
          if (in(corner[1]) != center_in) {  // 칸 1 · 3 을 잘라 낸다: (모서리 0, 1) · (2, 3)
            connect(edge[0], edge[1]);
            connect(edge[2], edge[3]);
          } else {  // 칸 0 · 2 를 잘라 낸다: (모서리 1, 2) · (3, 0)
            connect(edge[1], edge[2]);
            connect(edge[3], edge[0]);
          }
        }
      }
      // 거리 기울기 = 빈 쪽 (삼각형 앞면을 맞출 방향)
      float gx = 0, gy = 0, gz = 0;
      for (int i = 0; i < 8; ++i) {
        const float s = c[static_cast<std::size_t>(i)][0];
        gx += (i & 1) ? s : -s, gy += ((i >> 1) & 1) ? s : -s, gz += ((i >> 2) & 1) ? s : -s;
      }
      // 고리를 따라가며 부채꼴
      std::array<bool, 12> used{};
      for (int start = 0; start < 12; ++start) {
        if (vertex[static_cast<std::size_t>(start)] < 0 || used[static_cast<std::size_t>(start)] || link[static_cast<std::size_t>(start)][0] < 0) continue;
        std::vector<int> loop{start};
        used[static_cast<std::size_t>(start)] = true;
        int prev = -1, at = start;
        while (true) {
          const auto& l = link[static_cast<std::size_t>(at)];
          const int next = l[0] != prev ? l[0] : l[1];
          if (next < 0 || next == start || used[static_cast<std::size_t>(next)]) break;
          loop.push_back(next);
          used[static_cast<std::size_t>(next)] = true;
          prev = at, at = next;
        }
        for (std::size_t i = 1; i + 1 < loop.size(); ++i) {
          auto a = static_cast<std::uint32_t>(vertex[static_cast<std::size_t>(loop[0])]), bb = static_cast<std::uint32_t>(vertex[static_cast<std::size_t>(loop[i])]),
               cc = static_cast<std::uint32_t>(vertex[static_cast<std::size_t>(loop[i + 1])]);
          const auto& pa = out.positions[a];
          const auto& pb = out.positions[bb];
          const auto& pc = out.positions[cc];
          const std::array<float, 3> u{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]}, v{pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
          const float facing = (u[1] * v[2] - u[2] * v[1]) * gx + (u[2] * v[0] - u[0] * v[2]) * gy + (u[0] * v[1] - u[1] * v[0]) * gz;
          if (facing < 0.0F) std::swap(bb, cc);
          out.triangles.push_back({a, bb, cc});
        }
      }
    }
  recompute_normals(out);
  return out;
}

}  // namespace srf_point_cloud_reconstruction
