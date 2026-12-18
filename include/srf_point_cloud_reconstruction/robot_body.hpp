#pragma once
// 로봇 자기 몸 거르기는 srf-tf 로 옮겼다 (srf_tf/robot_body.hpp — cartographer 도 같이 쓴다). 여기서는 이름만 잇는다
#include "srf_tf/robot_body.hpp"

namespace srf_point_cloud_reconstruction {
using srf_tf::body_shapes;
using srf_tf::BodyShape;
using srf_tf::inside;
}  // namespace srf_point_cloud_reconstruction
