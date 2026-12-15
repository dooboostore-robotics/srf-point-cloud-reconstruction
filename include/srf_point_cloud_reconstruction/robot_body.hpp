#pragma once

// 로봇 자기 몸 거르기 (ROS robot_body_filter 와 같은 방식): URDF 링크마다 충돌 모양 (collision — 상자 · 원기둥 · 구, 메시는 STL 의 외곽 상자) 을
//   그 링크 좌표계에 둔다. 쓰는 쪽은 링크마다 TF (robot_state_publisher 가 낸다) 로 모양을 클라우드 좌표계에 놓고, 안 (+ 여유) 에 든 점을 버린다.
//   카메라가 어느 링크에 달렸는지는 몰라도 된다 — 클라우드 frame_id 와 TF 가 알려 준다. 순수 계산 (메시 파일 읽기만).
#include <array>
#include <string>
#include <vector>

#include "srf_engine/msgs.hpp"
#include "srf_engine/urdf.hpp"

namespace srf_point_cloud_reconstruction {

struct BodyShape {
  enum class Kind { Box, Cylinder, Sphere };
  std::string link;                           // URDF 링크 (TF 프레임 이름)
  srf_engine::msgs::Transform link_from_shape;  // 링크 좌표계에서 모양 가운데 · 방향 (원기둥 축 = z)
  Kind kind = Kind::Box;
  std::array<double, 3> half{};  // Box: 반 변 x · y · z, Cylinder: 반지름 · 반지름 · 반 길이, Sphere: 반지름
};

// package_path: package://<패키지>/<경로> 를 <package_path>/<패키지>/<경로> 로 찾는다 (ROS_PACKAGE_PATH 처럼). file:// 은 그대로.
//   못 읽은 메시는 빼고 warnings 에 적는다
std::vector<BodyShape> body_shapes(const srf_engine::UrdfRobot& robot, const std::string& package_path, std::string& warnings);

// p: 모양 좌표계 (가운데 원점) 의 점. padding 만큼 부풀려 본다
bool inside(const BodyShape& shape, const srf_engine::msgs::Vector3& p, double padding);

}  // namespace srf_point_cloud_reconstruction
