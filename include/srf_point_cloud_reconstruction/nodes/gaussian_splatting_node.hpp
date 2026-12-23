#pragma once
// gaussian_splatting: 걸으며 찍은 색 사진으로 스플랫 (사진 같은 겉모습) 을 배운다. 잰 모양은 point_cloud_reconstruction 의 면이 맡는다.
//   받는 것   <color_topic> · <depth_topic> 과 그 옆의 camera_info (realsense 노드와 같은 이름) · TF · <map_path_topic> (loop 뒤 고친 자세: 사진 자리만 옮기고 이어서 배운다)
//             · <slam_status_topic> (기본 "" = 끔: 바뀌면 비우고, idle 이면 사진을 안 받는다)
//   내는 것   <image_topic> Image — 마지막 사진 자리에서 본 스플랫의 그림 (enable_image) · diagnostics
//   서비스    <노드>/save (String: .ply 경로. 같은 폴더의 surface.ply 로 구멍을 채워 적는다 — fill_holes: full · none · 지름 m) · <노드>/reset
//   계산은 자기 스레드 하나가 한다. GPU 에는 우선순위가 없어, 사진이 오는 동안은 시간의 gpu_share 만 쓰고 쉰다 (SLAM 이 먼저). 사진이 idle_after 초 끊기면 쉬지 않는다
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "srf_engine/node.hpp"
#include "srf_point_cloud_reconstruction/cloud_history.hpp"
#include "srf_point_cloud_reconstruction/splat_map.hpp"
#include "srf_tf/buffer.hpp"
#include "srf_tf/tf_topics.hpp"

namespace srf_point_cloud_reconstruction {

class GaussianSplattingNode final : public srf_engine::Node {
 public:
  struct Stats {
    std::string device;           // 쓰는 장치 (사진이 오기 전에는 비어 있다)
    std::size_t photos = 0;       // 배우는 데 쓰는 사진
    std::size_t blurred = 0;      // 흔들려서 버린 장
    std::size_t no_pose = 0;      // 자세를 몰라 버린 장
    std::size_t bad = 0;          // 크기 · 바이트 · 인코딩이 안 맞아 버린 장
    std::size_t thinned = 0;      // max_photos 가 차서 뺀 겹친 사진
    std::size_t unlearned = 0;    // steps 를 다 쓴 뒤에 와서 안 배운 장
    std::size_t splats = 0;
    int steps = 0, steps_total = 0;  // 배운 걸음 · 지금 사진으로 배울 걸음
    double loss = 0.0, step_ms = 0.0;
    double remaining = 0.0;       // s: 지금 빠르기로 steps_total 까지
    std::string complaint;        // 마지막으로 버린 (bad) 까닭
    std::string error;            // 비어 있지 않으면 멈췄다: 그 까닭. reset 까지
  };

  explicit GaussianSplattingNode(srf_engine::Context& context, std::string name = "gaussian_splatting", std::map<std::string, srf_engine::ParamValue> parameters = {});
  ~GaussianSplattingNode() override;
  GaussianSplattingNode(const GaussianSplattingNode&) = delete;
  GaussianSplattingNode& operator=(const GaussianSplattingNode&) = delete;

  [[nodiscard]] Stats stats() const;

 private:
  void loop();
  struct Closing {  // 서비스는 부른 스레드에서 돈다: 소멸자가 도는 것을 기다리고, 늦게 온 것은 노드를 안 만진다
    std::shared_mutex mutex;
    bool closed = false;
  };
  bool take(const srf_engine::msgs::Image& depth);  // false = 자세가 안 온다 (걷지 않는다)
  void reject(const std::string& reason);
  void follow();
  void draw();
  void publish_status();

  srf_engine::Parameter<bool> enable_training_;
  srf_engine::Parameter<double> photo_period_, photo_distance_, photo_angle_deg_, max_blur_px_, exposure_, gpu_share_, idle_after_, image_period_;
  srf_engine::Parameter<std::int64_t> max_photos_, steps_, max_splats_, sh_degree_;
  srf_engine::Parameter<std::string> fill_holes_;
  std::string map_frame_, odom_frame_, base_frame_, device_;
  srf_engine::Publisher<srf_engine::msgs::Image> image_publisher_;

  // trainer_ · poses_ 는 trainer_mutex_ 아래 (저장 서비스도 쓴다), 나머지는 배우는 스레드만
  std::mutex trainer_mutex_;
  std::unique_ptr<SplatTrainer> trainer_;
  CloudHistory poses_;  // 찍은 사진마다 자세 (views 는 비워 둔다). 솎은 사진의 자세도 둔다: map_path 의 사이를 잇는 데 쓴다
  std::vector<std::size_t> photos_;  // 배우는 사진마다 poses_ 의 번호
  std::optional<srf_engine::msgs::Transform> last_photo_;  // odom 에서 본 마지막 사진 자리
  double last_photo_at_ = -1e18;
  srf_engine::msgs::CameraInfo photo_camera_;

  mutable std::mutex mutex_;  // 아래 모두
  std::condition_variable cv_;
  std::deque<srf_engine::msgs::Image> colors_;
  std::optional<srf_engine::msgs::Image> depth_;
  std::optional<srf_engine::msgs::CameraInfo> color_camera_, depth_camera_;
  std::optional<srf_engine::msgs::Path> path_;
  Stats stats_;
  std::string filled_;  // 마지막 저장에서 채운 스플랫 수, 또는 못 채운 까닭
  std::string slam_mode_;
  bool reset_ = false, closing_ = false;

  std::shared_ptr<Closing> closing_services_ = std::make_shared<Closing>();
  srf_tf::Buffer tf_buffer_;
  std::unique_ptr<srf_tf::TransformListener> tf_listener_;
  std::thread worker_;
};

}  // namespace srf_point_cloud_reconstruction
