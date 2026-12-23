#include "srf_point_cloud_reconstruction/splat_map.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "splat_render.hpp"

namespace srf_point_cloud_reconstruction {
namespace {

using Vec3 = std::array<float, 3>;
constexpr float kShBase = 0.28209479177387814F;  // 0 차 구면 조화 1 / (2 √π)
constexpr float kFirstOpacity = 0.1F;
constexpr float kFlatness = 0.1F;      // 면에서 만든 원판의 두께 / 너비
constexpr float kLoneSpacing = 0.01F;  // m — 이웃이 하나도 없는 점의 크기
constexpr float kMinSpacing = 1e-4F;   // m — 겹친 점의 크기가 0 (로그 −∞) 이 되지 않게

// 점마다 가까운 점 셋 (자기 말고) 까지 거리의 제곱평균제곱근. 자리에서 가운데로 나눈 k-d 나무
class Spacing {
 public:
  explicit Spacing(const std::vector<Vec3>& points) : points_(points), order_(points.size()) {
    std::iota(order_.begin(), order_.end(), 0U);
    build(0, order_.size(), 0);
  }
  [[nodiscard]] float at(std::size_t index) const {
    Near near;
    search(0, order_.size(), 0, index, near);
    if (near.count == 0) return kLoneSpacing;
    float sum = 0.0F;
    for (int i = 0; i < near.count; ++i) sum += near.squared[i];
    return std::max(std::sqrt(sum / static_cast<float>(near.count)), kMinSpacing);
  }

 private:
  struct Near {
    std::array<float, 3> squared{};  // 작은 것부터
    int count = 0;
    [[nodiscard]] float worst() const { return count < 3 ? std::numeric_limits<float>::infinity() : squared[2]; }
    void add(float value) {
      if (value >= worst()) return;
      int i = std::min(count, 2);
      for (; i > 0 && squared[i - 1] > value; --i) squared[i] = squared[i - 1];
      squared[i] = value;
      count = std::min(count + 1, 3);
    }
  };
  void build(std::size_t begin, std::size_t end, int axis) {
    if (end - begin < 2) return;
    const std::size_t middle = begin + (end - begin) / 2;
    const auto at = [this](std::size_t i) { return order_.begin() + static_cast<std::ptrdiff_t>(i); };
    std::nth_element(at(begin), at(middle), at(end), [&](std::uint32_t a, std::uint32_t b) { return points_[a][axis] < points_[b][axis]; });
    build(begin, middle, (axis + 1) % 3);
    build(middle + 1, end, (axis + 1) % 3);
  }
  void search(std::size_t begin, std::size_t end, int axis, std::size_t index, Near& near) const {
    if (begin >= end) return;
    const std::size_t middle = begin + (end - begin) / 2;
    const Vec3 &p = points_[index], &q = points_[order_[middle]];
    if (order_[middle] != index) near.add((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]));
    const float side = p[axis] - q[axis];
    const int next = (axis + 1) % 3;
    if (side < 0) search(begin, middle, next, index, near);
    else search(middle + 1, end, next, index, near);
    if (side * side >= near.worst()) return;
    if (side < 0) search(middle + 1, end, next, index, near);
    else search(begin, middle, next, index, near);
  }

  const std::vector<Vec3>& points_;
  std::vector<std::uint32_t> order_;
};

bool finite(const Vec3& v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }

// z 축을 normal 로 돌리는 회전 (w x y z)
std::array<float, 4> facing(const Vec3& normal) {
  const float length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
  const float x = normal[0] / length, y = normal[1] / length, w = 1.0F + normal[2] / length;  // 반각: (1 + z·n, z × n)
  if (w < 1e-6F) return {0.0F, 1.0F, 0.0F, 0.0F};                                            // 바로 뒤쪽: x 축으로 반 바퀴
  const float scale = 1.0F / std::sqrt(w * w + x * x + y * y);
  return {w * scale, -y * scale, x * scale, 0.0F};
}

// normals 가 비었으면 공, 있으면 원판
Splats splats_at(const std::vector<Vec3>& positions, const std::vector<std::array<std::uint8_t, 3>>& colors, const std::vector<Vec3>& normals) {
  Splats out;
  out.positions = positions;
  const Spacing spacing(positions);
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const float size = std::log(spacing.at(i));
    const bool flat = !normals.empty() && finite(normals[i]) && normals[i] != Vec3{};
    out.scales.push_back({size, size, flat ? size + std::log(kFlatness) : size});
    out.rotations.push_back(flat ? facing(normals[i]) : std::array<float, 4>{1.0F, 0.0F, 0.0F, 0.0F});
    out.opacities.push_back(std::log(kFirstOpacity / (1.0F - kFirstOpacity)));
    for (const std::uint8_t c : colors[i]) out.harmonics.push_back((static_cast<float>(c) / 255.0F - 0.5F) / kShBase);
  }
  return out;
}

// .ply 한 줄에 적는 칸의 이름, 적는 차례대로
std::vector<std::string> columns(std::size_t harmonics) {
  std::vector<std::string> names{"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"};
  for (std::size_t i = 3; i < harmonics; ++i) names.push_back("f_rest_" + std::to_string(i - 3));
  for (const char* name : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}) names.emplace_back(name);
  return names;
}

std::size_t size_of(const std::string& type) {  // 모르는 타입이면 0
  static const std::map<std::string, std::size_t> sizes{{"char", 1}, {"uchar", 1}, {"int8", 1}, {"uint8", 1}, {"short", 2}, {"ushort", 2}, {"int16", 2}, {"uint16", 2}, {"int", 4}, {"uint", 4}, {"int32", 4}, {"uint32", 4}, {"float", 4}, {"float32", 4}, {"double", 8}, {"float64", 8}};
  const auto found = sizes.find(type);
  return found == sizes.end() ? 0 : found->second;
}

}  // namespace

Splats initial_splats(const TsdfSurface& points) {
  if (points.positions.size() != points.colors.size()) throw std::invalid_argument("initial_splats: 점과 색의 수가 다르다");
  TsdfSurface kept;
  for (std::size_t i = 0; i < points.positions.size(); ++i) {
    if (!finite(points.positions[i])) continue;
    kept.positions.push_back(points.positions[i]);
    kept.colors.push_back(points.colors[i]);
  }
  return splats_at(kept.positions, kept.colors, {});
}

Splats initial_splats(const TsdfMesh& mesh) {
  const std::size_t count = mesh.positions.size();
  if (count != mesh.colors.size() || count != mesh.normals.size() || mesh.filled > mesh.triangles.size()) throw std::invalid_argument("initial_splats: 꼭짓점 · 색 · 법선의 수가 다르다");
  std::vector<bool> seen(count, false);
  for (std::size_t t = 0; t < mesh.triangles.size() - mesh.filled; ++t) {
    for (const std::uint32_t v : mesh.triangles[t]) seen.at(v) = true;
  }
  TsdfMesh kept;
  for (std::size_t i = 0; i < count; ++i) {
    if (!seen[i] || !finite(mesh.positions[i])) continue;
    kept.positions.push_back(mesh.positions[i]);
    kept.colors.push_back(mesh.colors[i]);
    kept.normals.push_back(mesh.normals[i]);
  }
  return splats_at(kept.positions, kept.colors, kept.normals);
}

Splats filling_splats(const TsdfMesh& mesh, const Splats& learned) {
  constexpr float kSpacing = 0.02F, kOpaque = 4.0F;       // m · logit
  constexpr float kNear = 0.02F, kEnough = 0.35F;         // m: 배운 스플랫이 면에서 이만큼 떠 있어도 덮은 것으로 · 덮은 정도 (0–1)
  constexpr float kLargest = 0.3F, kFaintest = 0.05F;     // m: 큰 스플랫도 여기까지만 본다 · 불투명도
  const std::size_t count = mesh.positions.size();
  if (count != mesh.colors.size()) throw std::invalid_argument("filling_splats: 꼭짓점 · 색의 수가 다르다");
  using Cell = std::array<int, 3>;
  const auto cell = [](float x, float y, float z) { return Cell{static_cast<int>(std::floor(x / kSpacing)), static_cast<int>(std::floor(y / kSpacing)), static_cast<int>(std::floor(z / kSpacing))}; };
  // 1) 면 위의 자리: 2 cm 칸마다 하나
  std::map<Cell, std::size_t> spot_of;
  TsdfMesh spots;  // 점 · 색 · 법선만
  for (const auto& [a, b, c] : mesh.triangles) {
    const Vec3 &p = mesh.positions.at(a), &q = mesh.positions.at(b), &r = mesh.positions.at(c);
    if (!finite(p) || !finite(q) || !finite(r)) continue;
    const Vec3 u{q[0] - p[0], q[1] - p[1], q[2] - p[2]}, v{r[0] - p[0], r[1] - p[1], r[2] - p[2]};
    const Vec3 normal{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    const float longest = std::max({std::hypot(u[0], u[1], u[2]), std::hypot(v[0], v[1], v[2]), std::hypot(u[0] - v[0], u[1] - v[1], u[2] - v[2])});
    const int parts = static_cast<int>(std::ceil(std::min(longest, 100.0F) / kSpacing));
    for (int i = 0; i < parts; ++i)
      for (int j = 0; i + j < parts; ++j) {
        const float s = (static_cast<float>(i) + 1.0F / 3.0F) / static_cast<float>(parts), w = (static_cast<float>(j) + 1.0F / 3.0F) / static_cast<float>(parts);
        const Vec3 at{p[0] + s * u[0] + w * v[0], p[1] + s * u[1] + w * v[1], p[2] + s * u[2] + w * v[2]};
        if (!spot_of.emplace(cell(at[0], at[1], at[2]), spots.positions.size()).second) continue;
        spots.positions.push_back(at), spots.normals.push_back(normal), spots.colors.emplace_back();
        for (std::size_t k = 0; k < 3; ++k) spots.colors.back()[k] = static_cast<std::uint8_t>((1 - s - w) * static_cast<float>(mesh.colors[a][k]) + s * static_cast<float>(mesh.colors[b][k]) + w * static_cast<float>(mesh.colors[c][k]) + 0.5F);
      }
  }
  const Splats all = splats_at(spots.positions, spots.colors, spots.normals);
  // 2) 배운 스플랫이 그 자리를 덮은 정도: 1 − Π (1 − 불투명도 · 가우스)
  std::vector<float> bare(all.size(), 1.0F);
  for (std::size_t i = 0; i < learned.size(); ++i) {
    const float alpha = 1.0F / (1.0F + std::exp(-learned.opacities[i]));
    const Vec3& p = learned.positions[i];
    if (!(alpha >= kFaintest) || !finite(p) || !finite(learned.scales[i])) continue;
    float r[9];
    splat::Math<float>::splat_rotation(learned.rotations[i].data(), r);
    Vec3 size{};
    for (std::size_t k = 0; k < 3; ++k) size[k] = std::hypot(std::exp(learned.scales[i][k]), kNear);
    const float reach = std::min(2.2F * std::max({size[0], size[1], size[2]}), kLargest);
    const Cell low = cell(p[0] - reach, p[1] - reach, p[2] - reach), high = cell(p[0] + reach, p[1] + reach, p[2] + reach);
    for (int x = low[0]; x <= high[0]; ++x)
      for (int y = low[1]; y <= high[1]; ++y)
        for (auto at = spot_of.lower_bound({x, y, low[2]}); at != spot_of.end() && at->first <= Cell{x, y, high[2]}; ++at) {
          const Vec3& q = all.positions[at->second];
          const Vec3 d{q[0] - p[0], q[1] - p[1], q[2] - p[2]};
          float far = 0.0F;
          for (std::size_t k = 0; k < 3; ++k) far += std::pow((r[k] * d[0] + r[3 + k] * d[1] + r[6 + k] * d[2]) / size[k], 2.0F);
          bare[at->second] *= 1.0F - alpha * std::exp(-0.5F * far);
        }
  }
  Splats out;
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (1.0F - bare[i] > kEnough) continue;
    out.positions.push_back(all.positions[i]), out.scales.push_back(all.scales[i]), out.rotations.push_back(all.rotations[i]), out.opacities.push_back(kOpaque);
    out.harmonics.insert(out.harmonics.end(), all.harmonics.begin() + static_cast<std::ptrdiff_t>(i * 3), all.harmonics.begin() + static_cast<std::ptrdiff_t>(i * 3 + 3));
  }
  return out;
}

bool write_splats(const std::string& path, const Splats& splats) {
  const std::size_t count = splats.size(), harmonics = splats.harmonics_per_splat();
  if (splats.sh_degree < 0 || splats.sh_degree > 3 || splats.scales.size() != count || splats.rotations.size() != count || splats.opacities.size() != count || splats.harmonics.size() != count * harmonics) return false;
  static std::atomic<unsigned> number{0};  // 같은 자리에 둘이 한꺼번에 저장해도 섞이지 않게
  const std::string temporary = path + "." + std::to_string(number++) + ".tmp";
  bool written = false;
  {
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    const auto names = columns(harmonics);
    file << "ply\nformat binary_little_endian 1.0\nelement vertex " << count << "\n";
    for (const auto& name : names) file << "property float " << name << "\n";
    file << "end_header\n";
    std::vector<float> row;
    for (std::size_t i = 0; i < count && file; ++i) {
      row.assign(splats.positions[i].begin(), splats.positions[i].end());
      row.insert(row.end(), 3, 0.0F);  // nx ny nz: 쓰는 곳은 없지만 표준 파일에 있다
      const auto color = splats.harmonics.begin() + static_cast<std::ptrdiff_t>(i * harmonics);
      row.insert(row.end(), color, color + static_cast<std::ptrdiff_t>(harmonics));
      row.push_back(splats.opacities[i]);
      row.insert(row.end(), splats.scales[i].begin(), splats.scales[i].end());
      row.insert(row.end(), splats.rotations[i].begin(), splats.rotations[i].end());
      file.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
    file.close();
    written = !file.fail();
  }
  std::error_code error;
  if (written) std::filesystem::rename(temporary, path, error);
  if (written && !error) return true;
  std::filesystem::remove(temporary, error);
  return false;
}

bool read_splats(const std::string& path, Splats& splats) {
  std::ifstream file(path, std::ios::binary);
  std::string line;
  const auto next = [&] {
    if (!std::getline(file, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
  };
  if (!next() || line != "ply") return false;
  std::map<std::string, std::size_t> offsets;  // float 칸 이름 → 한 줄 안의 자리
  std::size_t stride = 0, count = 0;
  int elements = 0;  // 첫 element 가 vertex 여야 한다 (그 뒤의 것은 안 읽는다)
  bool binary = false, ended = false;
  while (!ended && next()) {
    std::istringstream words(line);
    std::string word, type, name;
    words >> word;
    if (word == "end_header") {
      ended = true;
    } else if (word == "format") {
      binary = static_cast<bool>(words >> type) && type == "binary_little_endian";
    } else if (word == "element") {
      if (++elements == 1 && (!(words >> name >> count) || name != "vertex")) return false;
    } else if (word == "property" && elements == 1) {
      if (!(words >> type >> name) || size_of(type) == 0) return false;
      if (type == "float" || type == "float32") offsets[name] = stride;
      stride += size_of(type);
    }
  }
  if (!ended || !binary || elements == 0) return false;
  std::size_t rest = 0;
  while (offsets.count("f_rest_" + std::to_string(rest)) != 0) ++rest;
  Splats out;
  while (out.sh_degree < 3 && out.harmonics_per_splat() < rest + 3) ++out.sh_degree;
  const std::size_t harmonics = out.harmonics_per_splat();
  if (harmonics != rest + 3) return false;
  std::vector<std::size_t> at;
  for (const auto& name : columns(harmonics)) {
    const auto found = offsets.find(name);
    const bool normal = name == "nx" || name == "ny" || name == "nz";  // 안 쓰는 칸이라 없어도 된다
    if (found == offsets.end() && !normal) return false;
    at.push_back(normal ? 0 : found->second);
  }
  const auto start = file.tellg();
  file.seekg(0, std::ios::end);
  const auto bytes = static_cast<std::size_t>(file.tellg() - start);
  if (!file || count > bytes / stride) return false;  // 자리를 잡기 전에: 머리의 수를 믿지 않는다
  file.seekg(start);
  std::vector<char> row(stride);
  const auto value = [&](std::size_t column) {
    float v = 0.0F;
    std::memcpy(&v, row.data() + at[column], sizeof(v));
    return v;
  };
  for (std::size_t i = 0; i < count; ++i) {
    if (!file.read(row.data(), static_cast<std::streamsize>(stride))) return false;
    out.positions.push_back({value(0), value(1), value(2)});
    for (std::size_t c = 0; c < harmonics; ++c) out.harmonics.push_back(value(6 + c));
    const std::size_t tail = 6 + harmonics;
    out.opacities.push_back(value(tail));
    out.scales.push_back({value(tail + 1), value(tail + 2), value(tail + 3)});
    out.rotations.push_back({value(tail + 4), value(tail + 5), value(tail + 6), value(tail + 7)});
  }
  splats = std::move(out);
  return true;
}

}  // namespace srf_point_cloud_reconstruction
