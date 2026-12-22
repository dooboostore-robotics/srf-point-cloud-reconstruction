#pragma once

// concatenate_data: 여러 포인트 클라우드 (카메라 여럿 — 저마다 자기 광학 프레임) 를 TF 로 한 프레임 · 한 시각에 모아 하나로 낸다
//   (Autoware autoware_pointcloud_preprocessor 의 concatenate_data 와 같은 자리). 받는 쪽 (재구성 · ICP · cartographer) 은 토픽 하나만 본다.
//
//   묶음 (Autoware 의 collector): 클라우드는 시각이 가장 가까운 (timeout_sec 안) 묶음 — 그 입력이 아직 없는 — 에 들고, 없으면 새 묶음을 연다.
//     카메라마다 장이 몰려 와도 (렌더 · USB 가 한쪽을 늦춘다) 같은 시각끼리 묶인다. 묶음은 시각 차례로 낸다: 입력이 다 왔거나,
//     빠진 입력이 이미 더 늦은 묶음에 들어 (토픽마다 차례로 오니 다시 안 온다) 채워질 수 없거나, 연 지 timeout_sec 이 지나면 (온 것만).
//     이미 낸 시각보다 이른 클라우드는 버린다 (받는 쪽 ICP 는 시각이 늘어야 한다).
//   기준 시각 = 묶음에서 가장 늦은 클라우드 시각. 움직임 보정 (fixed_frame 이 있으면): 클라우드마다 자기 시각의 자기 프레임 →
//     fixed_frame → 기준 시각의 output_frame (tf2 시간 여행 조회). TF 가 아직 그 시각까지 안 왔으면 timeout 까지 다시 해 보고, 그래도 없으면 그 장은 버린다.
//
//   받는 것   input_topics 의 PointCloud2 (x · y · z FLOAT32, rgb 있으면 색) · TF
//   내는 것   <output_topic> PointCloud2 — frame <output_frame>, stamp = 기준 시각, 필드 x · y · z, rgb (모든 입력에 있을 때만 — 하나라도 없으면
//             빼고 한 번 경고), add_viewpoint 이면 vp_x · vp_y · vp_z (FLOAT32: 그 점을 찍은 센서 원점을 output_frame 에서 — PCL PointWithViewpoint)
//             diagnostics — 입력마다 status 하나 (받은 빈도 · 빠진 묶음 · TF 실패)
//
// Parameters (defaults; 토픽 · 프레임은 읽기 전용):
//   input_topics (필수, 문자열 목록), output_topic "points", output_frame "base_link",
//   fixed_frame "odom" ("" = 움직임 보정 없이 클라우드마다 자기 시각의 TF 로만), timeout_sec 0.1, add_viewpoint true, diagnostics_period 1.0 (s)
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "srf_engine/msgs.hpp"
#include "srf_engine/node.hpp"
#include "srf_tf/buffer.hpp"
#include "srf_tf/tf_topics.hpp"

namespace srf_point_cloud_reconstruction {

class PointCloudConcatenateNode final : public srf_engine::Node {
 public:
  explicit PointCloudConcatenateNode(srf_engine::Context& context, std::string name = "concatenate_data",
                                     std::map<std::string, srf_engine::ParamValue> parameters = {});
  ~PointCloudConcatenateNode() override;
  PointCloudConcatenateNode(const PointCloudConcatenateNode&) = delete;
  PointCloudConcatenateNode& operator=(const PointCloudConcatenateNode&) = delete;

 private:
  struct Input {
    std::string topic;
    std::uint64_t received = 0, misses = 0, tf_failures = 0;
    std::uint64_t received_at_report = 0;  // 지난 diagnostics 때의 received (빈도)
  };
  struct Collector {  // 한 시각의 묶음
    double stamp = 0.0;   // 처음 든 클라우드 시각 (짝 찾기)
    double opened = 0.0;  // 연 노드 시각 (timeout)
    std::vector<std::optional<srf_engine::msgs::PointCloud2>> clouds;  // 입력마다
  };

  void on_cloud(std::size_t input, const srf_engine::msgs::PointCloud2& cloud);
  // 낼 수 있는 묶음을 시각 차례로 낸다
  void publish_ready();
  // 묶음 하나를 합친다. force 가 아니면 TF 가 모자랄 때 nullopt (다음 차례로 미룬다)
  std::optional<srf_engine::msgs::PointCloud2> merge(const Collector& collector, bool force);
  void publish_diagnostics();

  std::string output_frame_, fixed_frame_;
  srf_engine::Parameter<double> timeout_;
  srf_engine::Parameter<bool> add_viewpoint_;
  srf_tf::Buffer tf_buffer_;
  std::unique_ptr<srf_tf::TransformListener> tf_listener_;
  srf_engine::Publisher<srf_engine::msgs::PointCloud2> publisher_;

  std::mutex mutex_;  // 아래 전부 (구독 · 타이머는 노드 줄에서 돌지만 diagnostics 와 나눈다)
  std::vector<Input> inputs_;
  std::deque<Collector> collectors_;  // 시각 차례
  std::optional<double> published_stamp_;  // 마지막으로 낸 기준 시각
  double reported_at_ = -1.0;
  bool rgb_warned_ = false;

  srf_engine::Timer timer_, diagnostics_timer_;
  std::vector<srf_engine::Subscription<srf_engine::msgs::PointCloud2>> subscriptions_;  // 마지막: 먼저 끊긴다
};

}  // namespace srf_point_cloud_reconstruction
