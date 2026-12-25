#pragma once

// TSDF (truncated signed distance field) 지도 — KinectFusion · voxblox · nvblox 와 같은 방식.
//   칸마다: 가장 가까운 표면까지의 거리 (카메라 쪽 + · 뒤 −, ±truncation 에서 자른다) 와 그 가중치 (max_weight 에서 멈춘다).
//   표면 = 거리가 0 을 지나는 칸. 칸은 8x8x8 블록으로 표면 둘레에만 만든다 (nvblox 처럼 블록 목록은 해시, 칸 값은 장치에).
//   장마다 시야 안 블록의 칸이 저마다 지금 장의 방향별 측정에 투영해 갱신한다 (KinectFusion 의 투영 갱신):
//     - 측정 표면 앞뒤 truncation 안: 그 거리로 가중 평균 (표면이 생기고 다듬어진다)
//     - 측정 표면보다 truncation 넘게 앞: +truncation (비었다) — 옮겨진 물체가 몇 장 안에 사라진다
//     - 측정 표면 뒤 (가려짐) · 그 방향에 측정 없음 (구멍 · 그리퍼 · 시야 밖): 그대로 둔다
//     - 판정은 depth 잡음 (depth_noise × 거리²) 만큼 넓히고, 표면 근처 거리는 광선 방향이 아니라 가장 가까운 측정점까지로 잰다
//       (비스듬히 · 멀리 본 바닥이 지워지지 않게). 칸 1.5 개 · 3σ 넘게 꿰뚫어 봤으면 옛 모습 (자리 · 색) 을 빨리 잊는다
//     - 방향 격자는 점 간격의 1.5 배: 측정이 있는 곳은 다 차고, 3x3 중 5 칸 넘게 빈 방향은 구멍 (depth 0 · 그리퍼) 이라 손대지 않는다
//   가중치 상한이 오래 본 칸도 바뀐 세계를 따라가게 하고, decay_half_life (0 = 끔) 는 시간으로도 잊게 한다 (nvblox 의 감쇠).
//   계산 장치 device: auto (cuda → gpu → mps → cpu) · cuda · gpu · mps · cpu — 못 쓰면 다음 것으로 (backend_name() 에 쓴 것).
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "srf_engine/msgs.hpp"

namespace srf_point_cloud_reconstruction {

struct TsdfOptions {
  double voxel_size = 0.01;      // m
  double truncation = 0.04;      // m — 표면 앞뒤로 이만큼까지 거리를 쌓는다
  double max_weight = 20.0;      // 가중치 상한 (작을수록 바뀐 세계를 빨리 따라간다)
  double max_range = 3.0;        // m — 카메라에서 이보다 먼 점은 표면으로 쌓지 않는다 (먼 depth 는 잡음이 크다)
  double clear_range = 0.0;
  double occluded_clear = 0.0;  // > 0: 다시 본 화각에서 이번 표면보다 이만큼 안쪽 뒤의 칸은 지우고 새로 쌓는다 (옮긴 물체 속의 옛 표면). 0 = 안 한다      // m — 이 거리까지의 먼 점은 비우는 데만 쓴다 (그 앞을 지나간 광선: 옮겨진 물체의 자국을 지운다). max_range 이하 = 끔
  double decay_half_life = 0.0;  // s — 가중치가 반이 되는 시간 (0 = 시간으로는 잊지 않는다)
  double min_weight = 0.2;       // 표면 · 메시로 내는 칸의 가중치 하한
  double min_view_angle = 0.1745;  // rad (10°) — 광선과 면 사이 각이 이보다 작은 측정은 버린다 (물체 끝에서 앞뒤 사이로 늘어진 점: laser_filters ScanShadowsFilter 와 같은 판정). 0 = 안 버린다
  bool weight_by_range = true;   // 측정 가중치: false = 늘 1, true = 1 / 거리² (1 m 안은 1) × 보는 각의 cos (nvblox 의 inverse square) — 가까이 · 똑바로 본 것이 이긴다
  double depth_noise = 0.005;    // m — 1 m 에서 depth 잡음 σ (거리² 로 커진다. D435 ≈ 5 mm). 판정 문턱을 이만큼 넓힌다
  std::string device = "auto";   // auto | cuda | gpu | mps | cpu
};

// 카메라 한 장을 방향 격자 (x/z, y/z) 로: 칸마다 가장 가까운 측정 (카메라 광학 프레임). 쌓기는 이것과 자세만 쓴다
struct TsdfView {
  float u0 = 0.0F, v0 = 0.0F, step = 0.004F;
  int cols = 0, rows = 0;
  std::vector<std::array<float, 3>> points;         // cols*rows, z 0 = 측정이 없다
  std::vector<std::array<std::uint8_t, 3>> colors;  // 같은 차례, 0 0 0 = 색을 모른다
  // 갖고 있다가 고친 자세로 다시 쌓으려고 줄인 것: 측정마다 6 바이트 (거리 1 mm · 칸 안 자리 1/16 · 색)
  [[nodiscard]] std::vector<std::uint8_t> pack() const;
  static TsdfView unpack(const std::vector<std::uint8_t>& bytes);
};

struct TsdfSurface {
  std::vector<std::array<float, 3>> positions;  // map 좌표 (칸에 떨어진 측정점의 평균 — 격자 무늬 없이)
  std::vector<std::array<std::uint8_t, 3>> colors;
};

// 표면 메시 (surface nets): TSDF 거리가 0 을 지나는 자리에 꼭짓점, 이웃 칸끼리 삼각형. 꼭짓점마다 색 (카메라 색) · 법선 (빈 쪽 = 카메라 쪽)
struct TsdfMesh {
  std::vector<std::array<float, 3>> positions, normals;  // map 좌표
  std::vector<std::array<std::uint8_t, 3>> colors;
  std::vector<std::array<std::uint32_t, 3>> triangles;   // 꼭짓점 번호
  std::size_t filled = 0;  // triangles 끝의 이만큼은 본 면이 아니라 fill_holes 가 덮은 것
};

class FreeSpace;
struct TsdfVoxels;
class SurfaceMesher;

// 메시 다듬기 (Taubin λ|μ): 꼭짓점을 이웃 평균 쪽으로 λ 당기고 μ 로 되민다 — 칸 (1 cm) 계단 · 깊이 잡음으로 튀는 면을 실제처럼 부드럽게,
//   Laplacian 만 하면 줄어드는 면이 제자리에 남는다 (|μ| 가 λ 보다 조금 커야 한다). 번 수만큼, 법선은 다듬은 삼각형으로 다시 구한다. 0 = 그대로
void smooth_mesh(TsdfMesh& mesh, int iterations, double lambda = 0.5, double mu = -0.53);
// 작은 구멍 덮기: 경계 고리 (반대 방향의 짝이 없는 모서리의 고리) 가운데 그것을 담는 공의 지름이 diameter (m) 보다 작은 것만 막는다. 0 = 안 한다. (Open3D fill_holes 의 hole_size 는 반지름이다)
//   꼭짓점은 새로 안 만든다 (색은 둘레의 것이 이어진다). 떨어진 조각의 바깥 둘레는 구멍이 아니라 그대로 둔다. 보여 주기만 할 것 — 못 본 곳을 본 것처럼 만든다: 덮은 삼각형은 TsdfMesh::filled 로 가른다
void fill_holes(TsdfMesh& mesh, double diameter);
// 표면 칸 점도 같은 식으로 (이웃 = 둘레 26 칸에 든 점) — 바닥 높이 · 기울기 추정과 물체 상자 (바닥에서 솟은 높이) 가 다듬은 표면으로 나온다.
//   메시는 정육면체 8 칸이 다 있어야 꼭짓점이 생겨 구멍이 많다 — 계산은 칸 점 전부로
void smooth_surface(TsdfSurface& surface, double voxel_size, int iterations, double lambda = 0.5, double mu = -0.53);
// 불러온 표면 (base — 저장했던 3D 지도) 을 지금 쌓은 표면 (live) 뒤에 붙인다. live 점이 있는 칸 (voxel_size) 의 base 점은 뺀다 (새로 본 것이 이긴다)
void append_uncovered(TsdfSurface& live, const TsdfSurface& base, double voxel_size);

namespace tsdf {
class TsdfBackend;
struct TsdfFrame;
}

class TsdfMap {
 public:
  explicit TsdfMap(TsdfOptions options = {});
  ~TsdfMap();
  TsdfMap(const TsdfMap&) = delete;
  TsdfMap& operator=(const TsdfMap&) = delete;

  // points: 카메라 광학 프레임의 점 (z 앞), colors: 같은 순서 (비었거나 rgb 0 이면 색을 모르는 점: 모양만 쌓고 이미 본 색은 그대로, 색이 한 번도 안 왔으면 회색). map_from_camera: 그 장을 찍은 카메라 자세. stamp: 찍은 시각 (s)
  // 360° 클라우드 (3D 라이다, x 앞 · y 왼쪽 · z 위) 로 비우기만: 정육면체 여섯 면 (90° 씩) 을 각각 카메라처럼 (clear_only) 넣는다
  void clear_360(const std::vector<std::array<float, 3>>& points, const srf_engine::msgs::Transform& map_from_sensor, double stamp);
  // clear_only: 비우기만 (색 없는 센서 — 3D 라이다를 면마다 나눠 넣는다): 측정 앞의 확실히 빈 칸만 고치고 새 칸 · 표면은 만들지 않는다
  void integrate(const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>& colors,
                 const srf_engine::msgs::Transform& map_from_camera, double stamp, bool clear_only = false);
  // 같은 것을 둘로: 방향 격자를 만들고 (자세 없이), 자세를 줘 쌓는다
  [[nodiscard]] TsdfView view(const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>& colors) const;
  void integrate(const TsdfView& view, const srf_engine::msgs::Transform& map_from_camera, double stamp, bool clear_only = false);
  // center 에서 radius (m) 보다 먼 블록 (비었다고 본 것도) 을 잊는다 (nvblox 의 clearOutsideRadius)
  void clear_outside_radius(const srf_engine::msgs::Vector3& center, double radius);
  // 비었다고 본 칸도 성기게 쌓을까 (free_space.hpp) — closed_mesh 가 쓴다. 끄면 쌓은 것을 버린다
  void carve_free_space(bool on);
  [[nodiscard]] bool carves_free_space() const { return space_ != nullptr; }
  [[nodiscard]] std::shared_ptr<const FreeSpace> free_space() const;  // 지금까지의 사본 (꺼져 있으면 nullptr)
  [[nodiscard]] const FreeSpace* observed_space() const { return space_.get(); }  // 사본 없이 (지도를 쥔 스레드에서만)
  void carve(const TsdfView& view, const srf_engine::msgs::Transform& map_from_camera);  // 비우기만: 지난 장들로 채울 때
  // 칸 전부의 사본 — 메시를 다른 스레드에서 만들 때 (SurfaceMesher::extract · closed_mesh 에 넣는다)
  [[nodiscard]] TsdfVoxels voxels() const;
  // 바뀐 블록만 다시 뽑을 때 (큰 방에서 화각만큼만 일하게): 쌓을 때마다 하나 느는 번호, 그 번호 뒤에 바뀌었거나 없어진 블록, 그 블록들의 칸 · 표면 (없는 블록은 건너뛴다)
  using Block = std::array<int, 3>;  // 칸 번호 / 8
  [[nodiscard]] std::uint64_t revision() const { return revision_; }
  [[nodiscard]] std::vector<Block> changed_since(std::uint64_t revision) const;
  [[nodiscard]] TsdfVoxels voxels(const std::vector<Block>& blocks) const;
  [[nodiscard]] TsdfSurface surface(const std::vector<Block>& blocks) const;
  // 표면 칸: 가중치 min_weight 이상, 거리가 칸 크기 3/4 보다 0 에 가깝고, 모습이 남은 칸
  [[nodiscard]] TsdfSurface surface() const;
  // 표면 메시: 꼭짓점 = 거리 부호가 바뀌는 칸 정육면체 (이웃 칸 8 개 중심) 마다 하나 — 0 을 지나는 모서리 자리의 평균.
  //   이웃 칸 사이 부호가 바뀌면 그 모서리를 둘러싼 정육면체 4 개의 꼭짓점을 네모 (삼각형 둘) 로. 가중치 min_weight 미만 · 모습이 없는 칸은 비운다
  [[nodiscard]] TsdfMesh mesh() const;  // SurfaceNetsMesher
  // 표면 메시를 고른 방법으로 (surface_mesher.hpp — SurfaceNetsMesher · MarchingCubesMesher)
  [[nodiscard]] TsdfMesh mesh(const SurfaceMesher& mesher) const;
  // 못 본 곳까지 빈틈없이 닫은 메시 (free_space.hpp closed_mesh, 다듬기까지). carve_free_space 를 켜 둔 동안 본 것으로, 꺼져 있으면 빈 메시
  [[nodiscard]] TsdfMesh closed_mesh(int smooth = 10, double lambda = 0.5, double mu = -0.53) const;
  [[nodiscard]] std::size_t blocks() const { return blocks_.size(); }
  [[nodiscard]] const TsdfOptions& options() const { return options_; }
  [[nodiscard]] const std::string& backend_name() const { return backend_name_; }
  // 장치를 못 쓰게 된 까닭 ("" = 탈이 없다): 켤 때 골라 둔 장치를 못 썼거나, 도중에 실패했다. 도중이면 쌓은 것을 cpu 로 옮겨 잇는다 (늦어도 다음 장에)
  [[nodiscard]] const std::string& fault() const { return fault_; }
  // 장치가 죽어 쌓은 것을 못 읽었다: 지도는 그 장부터 새로 쌓인다. 갖고 있던 장으로 되살리기는 부르는 쪽의 몫이고, 알았으면 found()
  [[nodiscard]] bool lost() const { return lost_; }
  void found() { lost_ = false; }

 private:
  // 측정 방향 격자의 칸마다: 물체 끝에서 늘어진 점을 버리고 (min_view_angle), 가중치 (weight_by_range) 를 정한다
  void judge(tsdf::TsdfFrame& frame, const srf_engine::msgs::Vector3& camera) const;
  // 방향 격자 + 자세 → 장치가 받는 한 장
  [[nodiscard]] tsdf::TsdfFrame frame_of(const TsdfView& view, const srf_engine::msgs::Transform& map_from_camera, bool clear_only) const;

  [[nodiscard]] bool on_cpu() const;
  void move_to_cpu(const std::vector<int>& fresh);
  [[nodiscard]] std::vector<int> slots_of(const std::vector<Block>& blocks) const;
  [[nodiscard]] TsdfSurface surface_of(const std::vector<int>& slots) const;
  [[nodiscard]] TsdfVoxels voxels_of(const std::vector<int>& slots) const;

  TsdfOptions options_;
  std::unique_ptr<FreeSpace> space_;  // carve_free_space 를 켰을 때만
  std::unique_ptr<tsdf::TsdfBackend> backend_;
  std::string backend_name_;
  mutable std::string fault_;  // const 인 읽기에서도 실패를 안다
  mutable bool lost_ = false;
  std::unordered_map<std::uint64_t, int> blocks_;  // 블록 번호 → 슬롯
  std::vector<std::array<int, 3>> slot_blocks_;     // 슬롯 → 블록 번호
  std::vector<int> free_slots_;
  int capacity_ = 0;
  double last_stamp_ = -1.0;
  std::uint64_t revision_ = 0;
  std::unordered_map<std::uint64_t, std::uint64_t> changed_;  // 블록 → 마지막으로 바뀐 번호 (없어진 블록도)
};

// blocks 와 그 둘레 rings 겹
std::vector<std::array<int, 3>> dilate(const std::vector<std::array<int, 3>>& blocks, int rings);

// 360° 라이다가 아무것도 안 맞은 방향 (거리 안에 아무것도 없다) 에 range 거리의 가짜 점을 더한다 — 비우기만 하는 장 (clear_only) 에 쓴다.
//   points: 라이다 프레임 (x 앞 · y 왼쪽 · z 위). 위아래 min_deg ~ max_deg 를 2° 줄 × 1° 칸으로 보고, 맞은 점이 없는 칸마다 하나.
//   shortcut: 2° × 1° 격자는 시뮬레이터 16 줄 라이다 몫이다 — 다른 라이다면 줄 간격을 파라미터로. 검은 · 투명한 면도 '없음' 으로 지운다
void add_lidar_misses(std::vector<std::array<float, 3>>& points, double range, double min_deg, double max_deg, double ring_deg = 2.0);

}  // namespace srf_point_cloud_reconstruction
