#pragma once
// 가우시안 스플랫 지도 (3D Gaussian Splatting, Kerbl 외 2023): 색 있는 반투명 타원체들로 공간을 나타낸다.
//   되는 것: 스플랫 자료 · 색 있는 점이나 TSDF 면에서 첫 스플랫 만들기 · 3DGS 표준 .ply 저장과 읽기.
//   아직 없는 것: 학습 (SplatTrainer::train 은 늘 던진다) · 그리기 · 노드 · 화면. 첫 스플랫은 학습의 시작값일 뿐 사진 같은 지도가 아니다.
#include <array>
#include <cstddef>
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
};

class SplatTrainer {
 public:
  // 사진들에 맞게 initial 을 고친 스플랫. **아직 없다: 부르면 늘 std::logic_error 를 던진다**
  [[nodiscard]] Splats train(const Splats& initial, const std::vector<SplatPhoto>& photos) const;
};

}  // namespace srf_point_cloud_reconstruction
