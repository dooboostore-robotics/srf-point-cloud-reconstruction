#pragma once

// PointCloud2 ↔ 점 · 색 배열 (x · y · z float32 + rgb — RealSense · ROS 와 같은 꼴). 순수 계산.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "srf_engine/msgs.hpp"

namespace srf_point_cloud_reconstruction {

// x · y · z (FLOAT32) 가 없거나 big endian · 데이터가 모자라면 false. rgb 가 없으면 회색
bool read_cloud(const srf_engine::msgs::PointCloud2& cloud, std::vector<std::array<float, 3>>& points,
                std::vector<std::array<std::uint8_t, 3>>& colors);

// 정리 안 된 클라우드 (height 1, point_step 16)
srf_engine::msgs::PointCloud2 make_cloud(const std::vector<std::array<float, 3>>& points, const std::vector<std::array<std::uint8_t, 3>>& colors,
                                         const std::string& frame_id, double stamp);

}  // namespace srf_point_cloud_reconstruction
