#pragma once
// 그 시각의 링크 자세에 놓은 자기 몸 (robot_body.hpp 의 모양들): 안의 점은 버린다
#include <algorithm>
#include <cmath>
#include <vector>

#include "srf_engine/math.hpp"
#include "srf_point_cloud_reconstruction/robot_body.hpp"
#include "srf_tf/buffer.hpp"

namespace srf_point_cloud_reconstruction {

class PlacedBody {
 public:
  PlacedBody(const std::vector<BodyShape>& shapes, srf_tf::Buffer& tf, const srf_engine::msgs::Header& cloud, double padding) : padding_(padding) {
    for (const auto& shape : shapes) try {
        const auto cloud_from_shape = srf_engine::math::compose(tf.lookup_transform(cloud.frame_id, shape.link, cloud.stamp).transform, shape.link_from_shape);
        placed_.push_back({&shape, srf_engine::math::inverse(cloud_from_shape)});
      } catch (const std::exception&) {  // 그 링크 TF 가 없다 — 그 모양은 못 뺀다
      }
  }
  [[nodiscard]] bool empty() const { return placed_.empty(); }
  [[nodiscard]] std::size_t size() const { return placed_.size(); }
  [[nodiscard]] bool covers(const std::array<float, 3>& point) const {
    const srf_engine::msgs::Vector3 p{point[0], point[1], point[2]};
    return std::any_of(placed_.begin(), placed_.end(), [&](const Placed& s) { return inside(*s.shape, srf_engine::math::apply(s.shape_from_cloud, p), padding_); });
  }

 private:
  struct Placed {
    const BodyShape* shape;
    srf_engine::msgs::Transform shape_from_cloud;
  };
  double padding_;
  std::vector<Placed> placed_;
};

}  // namespace srf_point_cloud_reconstruction
