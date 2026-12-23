#pragma once
// 가우시안 스플랫 지도 (3D Gaussian Splatting, Kerbl 외 2023): 색 있는 반투명 타원체들로 공간을 나타낸다.
//   되는 것: 스플랫 자료 · 색 있는 점이나 TSDF 면에서 첫 스플랫 만들기 · 3DGS 표준 .ply 저장과 읽기 · 사진으로 학습 (OpenCL GPU, 적으면 cpu).
//   걸으며 배우고 지도와 같이 저장하는 것은 nodes/gaussian_splatting_node.hpp, 보여 주는 것은 srf-map 의 splats 레이어 (map_splats_loaded).
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "srf_engine/msgs.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace srf_point_cloud_reconstruction {

// 스플랫들. 배열은 모두 같은 차례. 값은 .ply 에 적히는 꼴 그대로다 (학습이 고치는 것도 이 값이고, 저장했다 읽어도 한 비트도 안 바뀐다)
struct Splats {
  int sh_degree = 0;                            // 색의 구면 조화 차수 0–3 (0 = 어디서 봐도 같은 색)
  std::vector<std::array<float, 3>> positions;  // 가운데 (map 좌표, m)
  std::vector<std::array<float, 3>> scales;     // 세 축의 표준 편차 (m) 의 자연로그: 크기 = exp(s)
  std::vector<std::array<float, 4>> rotations;  // 축의 회전 w x y z (msgs::Quaternion 과 차례가 다르다. 학습한 파일은 길이가 1 이 아닐 수 있다: 저장 · 읽기는 그대로 두니 회전으로 쓰는 쪽이 맞춘다)
  std::vector<float> opacities;                 // 불투명도의 logit: 불투명도 = 1 / (1 + exp(-o))
  std::vector<float> harmonics;                 // 스플랫마다 harmonics_per_splat() 개: 기본색 r g b, 그다음 r 의 나머지 · g 의 나머지 · b 의 나머지. 기본색 (0–1) = 0.5 + 0.28209479 × 값
  [[nodiscard]] std::size_t size() const { return positions.size(); }
  [[nodiscard]] std::size_t harmonics_per_splat() const { return 3U * static_cast<std::size_t>((sh_degree + 1) * (sh_degree + 1)); }
};

// 첫 스플랫: 점마다 하나, 크기 = 가까운 점 셋까지 거리의 제곱평균제곱근, 불투명도 0.1, 색은 점의 색 (차수 0). 유한하지 않은 점은 뺀다.
//   색 있는 점: 공 모양. positions 와 colors 의 수가 다르면 std::invalid_argument
[[nodiscard]] Splats initial_splats(const TsdfSurface& points);
//   면: 꼭짓점마다 법선 쪽으로 납작한 (두께 1/10) 원판. 본 삼각형이 하나도 안 쓰는 꼭짓점 (구멍을 덮은 삼각형 TsdfMesh::filled 만 쓰는 것 · 아무도 안 쓰는 것) 은 뺀다.
//   배열 길이가 안 맞거나 없는 꼭짓점을 가리키는 삼각형이 있으면 std::logic_error (invalid_argument · out_of_range)
[[nodiscard]] Splats initial_splats(const TsdfMesh& mesh);
// 면 (본 삼각형 · 채운 삼각형 다) 위에서 learned 가 덜 덮은 자리의 불투명하고 납작한 스플랫, 2 cm 마다 (차수 0). 사진이 뚫고 본 자리까지 빼려면 SplatTrainer::filled
[[nodiscard]] Splats filling_splats(const TsdfMesh& mesh, const Splats& learned);

// 3DGS 표준 .ply (binary little endian, float: x y z · nx ny nz (0) · f_dc_* · f_rest_* · opacity · scale_* · rot_*).
// 임시 파일에 쓰고 이름을 바꾼다 (쓰다 꺼져도 앞 파일이 남는다). 배열 길이가 안 맞거나 못 쓰면 false
bool write_splats(const std::string& path, const Splats& splats);
// 다른 도구가 적은 것도 읽는다 (칸은 이름으로 찾고 모르는 칸은 건너뛴다). 못 열거나 꼴이 다르거나 스플랫이 모자라면 false 이고 splats 는 그대로다
bool read_splats(const std::string& path, Splats& splats);

// 학습에 넣는 사진 한 장
struct SplatPhoto {
  srf_engine::msgs::Image image;               // rgb8
  srf_engine::msgs::CameraInfo camera;         // k 만 쓴다: 왜곡을 편 사진이어야 한다
  srf_engine::msgs::Transform map_from_camera;  // 찍은 순간의 색 카메라 자세 (광학 프레임: x 오른쪽 · y 아래 · z 앞)
  srf_engine::msgs::Image depth;               // 색 화소에 맞춘 깊이 (16UC1 mm, 0 = 모른다). 비면 (data 없음) 깊이 없이 배운다
  std::array<double, 6> row_motion{};          // 롤링 셔터: 한 줄 읽는 동안의 움직임 (x_아래줄 = x + 돎 × x + 옮김, 광학 프레임, rad · m). 자세는 가운데 줄 것
};

// 깊이 카메라의 깊이 (16UC1 mm) 를 색 화소에 맞춘다 (SplatPhoto::depth). 여럿이 겹치면 가까운 것, 아무것도 안 닿은 화소는 0
srf_engine::msgs::Image align_depth(const srf_engine::msgs::Image& depth, const srf_engine::msgs::CameraInfo& depth_camera, const srf_engine::msgs::CameraInfo& color_camera, const srf_engine::msgs::Transform& color_from_depth);

struct SplatOptions {
  int steps = 20000;             // 많아야 이만큼. 사진 한 장이 200 걸음을 연다: 학습률과 늘리기의 일정은 마지막 사진부터 steps_total 까지에 맞춰진다
  int sh_degree = 1;             // 색의 구면 조화 차수 (1000 걸음마다 한 차씩 올린다)
  std::size_t max_splats = 500000;
  double ssim_weight = 0.2;      // 손실 = (1 − w) L1 + w (1 − SSIM)
  double depth_weight = 2.0;     // 깊이 L1 의 무게 (0 = 안 쓴다)
  std::string device = "auto";   // auto | cuda | gpu | mps | cpu. GPU 를 못 쓰면 std::runtime_error (까닭): cpu 는 적었을 때만 쓴다
};

struct SplatPicture {
  int width = 0, height = 0;
  std::vector<std::uint8_t> rgb;     // 화소마다 셋
  std::vector<float> depth, cover;   // 깊이 (m, 덮은 만큼으로 평균. 0 = 없다) · 덮은 정도 (0–1)
};

// 사진들에 맞게 스플랫을 고친다 (3D Gaussian Splatting 의 학습). 노드 · 스레드를 모른다: 부르는 쪽이 step 을 돌린다.
//   사진마다 밝기 배율을 같이 배운다 (자동 노출). 자세는 고치지 않는다: 어긋난 자세는 흐린 그림이 된다
class SplatTrainer {
 public:
  explicit SplatTrainer(Splats initial = {}, SplatOptions options = {});  // 비면 사진의 깊이에서 시작한다. 배열 길이가 안 맞으면 std::invalid_argument
  ~SplatTrainer();
  SplatTrainer(const SplatTrainer&) = delete;
  SplatTrainer& operator=(const SplatTrainer&) = delete;

  std::size_t add(const SplatPhoto& photo);  // 사진 번호. 깊이가 있고 스플랫이 아직 안 덮은 곳에는 첫 스플랫을 놓는다. rgb8 이 아니거나 크기 · 카메라 값이 안 맞으면 std::invalid_argument
  std::size_t thin();  // 가장 겹친 두 사진 가운데 오래된 것을 뺀다. 그 번호를 돌려주고 뒤의 번호는 하나씩 당겨진다. 사진이 둘이 안 되면 std::logic_error
  // SLAM 이 지나온 자세를 고쳤다: 사진마다 새 자세 (넣은 차례). 스플랫은 저를 처음 놓은 사진을 따라간다 (첫 스플랫으로 준 것은 그대로)
  void move(const std::vector<srf_engine::msgs::Transform>& map_from_camera);
  double step();                             // 사진 한 장으로 한 걸음, 그 손실. 사진 · 스플랫이 없으면 std::logic_error
  void leave_gpu();  // 그만 배우고 GPU 메모리를 다 돌려준다. 배운 것은 PC 에 남아 splats · filled · move · picture 는 된다 (느리다). 사진의 색은 버리므로 step 은 std::runtime_error. 못 읽으면 std::runtime_error
  [[nodiscard]] int steps_done() const;
  [[nodiscard]] int steps_total() const;     // 지금 사진으로 배울 걸음: min(steps, 사진 x 200). 여기까지 하고 사진을 기다리면 된다 (step 이 막지는 않는다)
  [[nodiscard]] std::size_t size() const;    // 지금 스플랫 수
  [[nodiscard]] Splats splats() const;       // 불투명도를 되돌린 (3000 걸음마다) 직후에는 되돌리기 전의 불투명도로
  // splats() 가 덜 덮은 자리에 면을 얹은 것 (filling_splats): 배운 사진이 뚫고 본 자리 (잰 깊이 · 없으면 그린 깊이보다 앞) 는 뺀다 — 못 잰 자리를 채운 면은 진짜 물건 앞을 막는다. 배우는 스플랫은 그대로다
  [[nodiscard]] Splats filled(const TsdfMesh& mesh) const;
  [[nodiscard]] std::array<double, 3> gain(std::size_t photo) const;  // 그 사진의 밝기 배율 r g b (모든 사진의 기하 평균이 1)
  [[nodiscard]] SplatPicture picture(const srf_engine::msgs::CameraInfo& camera, const srf_engine::msgs::Transform& map_from_camera, const std::array<double, 6>& row_motion = {}) const;
  [[nodiscard]] const std::string& backend_name() const;  // 쓰는 장치 ("cuda: …" · "cpu")

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace srf_point_cloud_reconstruction
