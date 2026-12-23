#pragma once
// esdf: 팔 계획기에 줄 3D 지도 (nvblox_node 의 ESDF 서비스 자리). 구름과 TF 로 제 TSDF 를 쌓고, 물으면 상자 안 칸마다 거리를 준다.
//   받는 것   <cloud_topic> PointCloud2 — 자기 몸을 뺀 것이어야 한다 (point_cloud_reconstruction 이 내는 points) · TF <global_frame> → 구름 frame_id
//   서비스    <노드>/get_esdf_and_gradient (nvblox_msgs/srv/EsdfAndGradients) — frame_id 는 global_frame 이어야 한다. 못 본 칸은 메우지 않고 못 봤다고 준다
//   보여 주는 지도와 따로 쌓는 까닭: 팔이 믿으려면 더 여러 번 잰 칸만 물체로 보고 (min_weight), 먼 벽으로 빈 곳을 재고 (clear_range_m),
//   loop 를 닫아도 뛰지 않는 odom 에 쌓아야 한다. 구름 자세가 갑자기 1 m 넘게 뛰면 (odom 이 새로 시작했다) 비우고 다시 쌓는다
//   깊이 카메라의 헛것: smallest_piece (칸, 기본 0 = 끔) 보다 작은 조각이 본 빈 곳에 떠 있으면 물체로 안 본다 (drop_floating) — 본 것을 버리는 것이라 켤지는 앱이 정한다
//   shortcut: 지나온 곳의 칸을 버리지 않는다 (nvblox 의 map_clearing_radius_m 이 없다), 오래 도는 로봇이면 TsdfMap 에 멀리 있는 블록 지우기를
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "srf_engine/msgs/nvblox_msgs.hpp"
#include "srf_engine/node.hpp"
#include "srf_point_cloud_reconstruction/esdf.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"
#include "srf_tf/buffer.hpp"
#include "srf_tf/tf_topics.hpp"

namespace srf_point_cloud_reconstruction {

class EsdfNode final : public srf_engine::Node {
 public:
  explicit EsdfNode(srf_engine::Context& context, std::string name = "esdf", std::map<std::string, srf_engine::ParamValue> parameters = {});
  ~EsdfNode() override;
  EsdfNode(const EsdfNode&) = delete;
  EsdfNode& operator=(const EsdfNode&) = delete;

 private:
  void loop();
  void reset();
  [[nodiscard]] srf_engine::msgs::nvblox_msgs::EsdfAndGradientsResponse esdf(const srf_engine::msgs::nvblox_msgs::EsdfAndGradientsRequest& request);

  srf_engine::Parameter<std::string> global_frame_;
  srf_engine::Parameter<double> integrate_period_, min_weight_, unobserved_value_;
  srf_engine::Parameter<std::int64_t> smallest_piece_;
  TsdfOptions options_;
  DistanceTransform distance_;

  std::mutex map_mutex_;  // map_ · distance_ · stamp_
  std::unique_ptr<TsdfMap> map_;
  double stamp_ = 0.0;

  std::mutex mutex_;  // pending_ · closing_
  std::condition_variable cv_;
  std::optional<srf_engine::msgs::PointCloud2> pending_;
  bool closing_ = false;

  srf_tf::Buffer tf_buffer_;
  std::unique_ptr<srf_tf::TransformListener> tf_listener_;
  std::thread worker_;
};

}  // namespace srf_point_cloud_reconstruction
