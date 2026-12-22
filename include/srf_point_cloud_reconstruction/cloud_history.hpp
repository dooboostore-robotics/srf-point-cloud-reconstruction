#pragma once
// 쌓은 장들을 줄여 갖고 있다가, SLAM 이 loop 를 닫아 지나온 자세를 고치면 (map_path) 고친 자세로 처음부터 다시 쌓는다 (BundleFusion 의 re-integration 과 같은 목적).
//   빼고 다시 넣는 것 (de-integration) 은 하지 않는다: 가중치 상한 · 비우기 때문에 넣은 것이 그대로 빠지지 않는다
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "srf_engine/msgs.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"

namespace srf_point_cloud_reconstruction {

class CloudHistory {
 public:
  struct Shot {
    double stamp = 0.0;
    srf_engine::msgs::Transform map_from_cloud, map_from_odom, odom_from_base;  // 쌓을 때 쓴 것 (map_from_cloud 는 바닥 보정까지)
    std::vector<std::pair<srf_engine::msgs::Transform, std::vector<std::uint8_t>>> views;  // 센서마다 (구름 ← 센서, TsdfView::pack)
  };
  // limit_bytes 를 넘으면 덜 움직인 장부터 솎는다 (간격을 2 cm · 1° 에서 두 배씩): 지나온 곳은 다 남고 촘촘함만 준다. 서 있기만 하면 늘지 않는다
  void add(Shot shot, std::size_t limit_bytes);
  void thin(std::size_t limit_bytes);
  void clear();
  // 고친 자세들. 하나라도 갖고 있는 때와 겹치면 true. path 의 자세는 base (cartographer 의 tracking_frame), path.header.stamp 는 고친 때
  bool correct(const srf_engine::msgs::Path& path);
  // i 번째 장의 고친 자세 (map ← 구름). 고친 적이 없으면 쌓을 때 것
  [[nodiscard]] srf_engine::msgs::Transform corrected(std::size_t i) const;
  // 쌓은 자세에서 1 cm · 0.3° 넘게 옮겨진 장이 있나 (없으면 다시 쌓을 것이 없다)
  [[nodiscard]] bool moved() const;
  // 고친 자세로 다 쌓았다: 이제 그것이 쌓은 자세다
  void settle();
  [[nodiscard]] const std::vector<Shot>& shots() const { return shots_; }
  [[nodiscard]] std::size_t bytes() const { return bytes_; }

 private:
  [[nodiscard]] bool spaced(const Shot& a, const Shot& b) const;  // spacing_ 만큼 움직였나
  std::vector<Shot> shots_;
  std::vector<std::pair<double, srf_engine::msgs::Transform>> corrections_;  // 시각 · 고친 map ← odom
  double corrected_until_ = 0.0;  // 고친 때 (path 의 stamp): 그 뒤의 장은 이미 고친 map ← odom 으로 쌓았다
  std::size_t bytes_ = 0;
  double spacing_ = 0.0;  // m (각은 1 cm 마다 0.5°)
};

}  // namespace srf_point_cloud_reconstruction
