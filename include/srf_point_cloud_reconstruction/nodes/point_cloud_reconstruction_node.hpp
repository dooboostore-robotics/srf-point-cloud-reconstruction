#pragma once

// point_cloud_reconstruction: 포인트 클라우드 · TF · 2D 지도만으로 3D 공간 (TSDF) 을 다시 만들고 바닥 위 물체를 3D 마커로 낸다 (nvblox 와 같은 자리).
//   화면 · 로봇 모양 · 시뮬레이터는 모른다 — 받아서 계산하고 토픽으로 낼 뿐이다 (그리는 것은 쓰는 쪽).
//
//   받는 것
//     <cloud_topic>    PointCloud2 (x · y · z float32, rgb 있으면 색) — TSDF 에 쌓는다 (integrate_period 마다 한 장, 일하는 스레드에서)
//     TF <map_frame> → 클라우드 frame_id   그 장을 찍은 시각의 카메라 자세
//     <map_topic>      OccupancyGrid (latched, 없어도 된다) — 지도에서 막힌 칸 (벽 · 아는 장애물, 5 cm 넓혀) 의 물체는 뺀다
//     <description_topic>  robot_description (latched, 없어도 된다) — 로봇 자기 몸 (팔 · 그리퍼 포함) 을 클라우드에서 뺀다:
//                      링크마다 충돌 모양 (robot_body.hpp) 을 그 시각의 링크 TF 에 놓고 안 (+ self_filter_padding) 의 점을 버린다.
//                      어느 링크가 무엇인지 알려 줄 것은 없다 — URDF 의 모든 링크, TF 는 robot_state_publisher 가 낸다
//   내는 것 (쌓을 때마다)
//     <objects_topic>  MapMarkers — 바닥 위 물체마다 마커 하나: kind "object", frame <map_frame>, owner 이 노드 이름,
//                      pose = 상자 가운데 (z 는 높이 중간), 방향은 local x = 장축 (가장 긴 쪽 — 세워진 것은 위아래) · y = 가운데 축 ·
//                      z = 짧은 축, scale = 그 순서의 길이 (m, x ≥ y ≥ z) — object_boxes.hpp box_pose. properties: points (표면 칸 수).
//                      persistent false — 매번 전부 다시 낸다 (이름 object_<n> 은 그 장 안에서만 고유)
//     <floor_topic>    MapMarkers — 바닥을 잰 칸 (floor_cell 20 cm) 마다 마커 하나: kind "floor", pose.position = 칸 가운데 · 그 칸 바닥 높이 (map z),
//                      scale = (칸, 칸, 0), properties: points. 물체 높이는 이 바닥에서 잰다 — 쓰는 쪽이 칸 가운데를 이어 바닥 면으로 그린다
//     <surface_topic>  PointCloud2 (<map_frame>, x · y · z float32 + rgb) — TSDF 표면 칸마다 점 하나 (칸 안 측정점의 평균 자리 · 색). 3D 지도
//     <points_topic>   PointCloud2 (클라우드 frame_id 그대로 · 그 장의 시각) — 자기 몸을 뺀 이번 장. 위치 추정 (cartographer) 의 입력
//
// Parameters (defaults) — 시작 값은 Context::Options::parameters, 실행 중에는 파라미터 서비스로:
//   cloud_topic "camera/depth/color/points", map_topic "map", objects_topic "point_cloud_reconstruction/objects",
//   surface_topic "map_surface", points_topic "points" (둘 다 srf_engine 의 공식 이름),
//   loaded_surface_topic "map_surface_loaded" (불러온 지도의 3D 표면 — map_server 가 load 때 내고 unload 때 빈 것을 낸다. 받으면 쌓던 것을 비우고
//   그것을 바탕으로 깐다: surface_topic 에는 바탕 + 새로 쌓은 것이 나간다 (같은 칸은 새로 쌓은 것. 바탕의 점은 rgb 의 맨 위 바이트가 1). "" = 안 받는다),
//   occluded_clear_m 0.0 (예: 1.5 — 다시 본 화각에서 이번 표면 (이웃 3x3 모두) 보다 truncation 넘게 · 이 거리 안쪽 뒤의 옛 칸을 지운다:
//   옮긴 물체 속에 갇힌 옛 표면. 그 안쪽의 진짜 뒷면 (얇은 상자 · 상자 바로 뒤 벽) 도 앞에서 보는 동안 지워지고 뒤에서 다시 보면 쌓인다), clear_cloud_topic "" (예: "lidar/points" — 360° 3D 라이다: 표면은 안 만들고, 그 광선이 지나간 칸만 비운다. 카메라가 안 보는 옆 · 뒤 ·
//   위에서 옮겨진 물체의 자국이 지워진다. "" = 안 받는다), slam_status_topic "" (예: "slam_status" — SLAM 이 바뀔 때마다 (멈춤 · 새 탐사 · 위치 추정) 쌓던 것을 비우고, idle 인 동안은 쌓지도 내지도 않는다. "" = 안 본다), floor_topic "point_cloud_reconstruction/floor", map_frame "map", description_topic "robot_description",
//   self_filter_padding 0.02 (m, 몸 모양을 부풀리는 여유. 0 = 몸을 안 뺀다),
//   device "auto" (TSDF 계산 장치: auto = cuda → gpu → mps → cpu · cuda · gpu · mps · cpu — 못 쓰면 다음 것으로),
//   voxel_size 0.01 (m), truncation 0.04 (m), max_weight 20, decay_half_life 0 (s, 0 = 끔),
//   depth_noise 0.005 (m — 1 m 에서 depth 잡음 σ, 거리² 로 커진다. 클수록 덜 지운다),
//   min_weight 0.2 (이보다 가벼운 칸은 표면 · 메시로 안 낸다), min_view_angle_deg 10 (광선을 따라 늘어선 측정 — 물체 끝의 늘어진 점 — 을 버리는 각, 0 = 안 버린다),
//   weight_by_range true (측정 가중치 1 / 거리² × cos: 가까이 · 똑바로 본 것이 이긴다. 끄면 min_weight 2 쯤으로),
//   max_range_m 3.0 (카메라에서 이보다 먼 점은 표면으로 쌓지 않는다), clear_range_m 0 (이 거리까지의 먼 점은 그 앞 칸을 비우는 데만 쓴다 —
//   옮겨진 물체의 자국이 뒤의 먼 벽을 볼 때 지워진다. max_range_m 이하 = 끔), integrate_period 0.2 (s, 클라우드를 쌓는 간격), mesh_period 1.0 (s, 메시를 새로 만드는 간격),
//   mesher "surface_nets" (메시 리스너에 줄 표면 메시를 만드는 방법: surface_nets · marching_cubes — surface_mesher.hpp),
//   mesh_topic "point_cloud_reconstruction/mesh" (색 있는 면, nvblox_msgs/Mesh: 바뀐 블록만, 받는 쪽이 있을 때만 만든다. 나중에 붙은 쪽은 구독한 뒤 서비스 <노드>/get_mesh 로 전체를 받고 그 seq 보다 새 것만 넣는다),
//   enable_mesh · enable_objects · enable_floor true (토픽 스위치. objects 와 floor 를 다 끄면 물체를 찾지도 않는다),
//   enable_reintegration true (loop 를 닫아 고친 자세 (map_path_topic "map_path", nav_msgs/Path) 가 오면 갖고 있던 장들로 처음부터 다시 쌓는다 — cloud_history.hpp),
//   reintegration_memory_mb 500 (갖고 있는 장의 상한, 넘으면 덜 움직인 장부터 뺀다), base_frame "base_footprint" (그 자세들이 가리키는 frame),
//   fill_holes "none" (메시 리스너에 줄 메시의 구멍 — 글자다, yaml 에서는 따옴표로: "none" = 본 면만 · "0.15" = 지름이 15 cm 까지인 구멍만 덮는다 ·
//   "full" = 방 안의 가려진 곳을 다 덮는다: 카메라가 비었다고 본 부피의 겉면 (free_space.hpp), 비었다고 본 통로 · 문과 못 본 천장 · 벽 바깥은 막지 않는다.
//   보여 주는 메시에만: surface 토픽 · 물체 · 바닥에는 안 들어간다 — 못 본 곳을 본 것으로 만들면 위험하다. 덮은 만큼은 stats 의 mesh_filled_*. 바꾸면 다음 메시부터, 지도는 그대로),
//   smooth 10 (표면을 Taubin 으로 다듬는 번 수 — 바닥 높이 · 기울기, 물체 상자 높이, surface 토픽, 메시 모두 다듬은 표면으로. 0 = 칸 그대로),
//   smooth_lambda 0.5 (이웃 평균 쪽으로 당기는 비율, 0 ~ 1), smooth_mu -0.53 (되미는 비율, -1 ~ 0 — |μ| > λ 라야 면이 줄지 않는다).
//   TSDF 값을 바꾸면 지도를 처음부터 다시 쌓는다
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "srf_engine/msgs.hpp"
#include "srf_engine/msgs/nvblox_msgs.hpp"
#include "srf_engine/node.hpp"
#include "srf_point_cloud_reconstruction/object_boxes.hpp"
#include "srf_point_cloud_reconstruction/free_space.hpp"
#include "srf_point_cloud_reconstruction/robot_body.hpp"
#include "srf_point_cloud_reconstruction/surface_cache.hpp"
#include "srf_point_cloud_reconstruction/surface_mesher.hpp"
#include "srf_point_cloud_reconstruction/tsdf_map.hpp"
#include "srf_tf/buffer.hpp"
#include "srf_tf/tf_topics.hpp"

namespace srf_point_cloud_reconstruction {

class PointCloudReconstructionNode final : public srf_engine::Node {
 public:
  struct Stats {
    std::string device;        // TSDF 를 계산하는 장치 (예: "mps: Apple M1 Max")
    std::string trouble;       // 그 장치의 탈 ("" = 없다): cpu 로 바뀌었다 · 지도를 잃었다, 까닭까지 — 진단 "<노드>: 3D 지도" 의 글
    std::size_t blocks = 0;    // TSDF 블록 (8x8x8 칸)
    std::size_t surface = 0;   // 그중 표면 칸
    std::size_t objects = 0;   // 바닥 위 물체
    std::uint64_t clouds = 0;  // 쌓은 클라우드 수
    std::uint64_t points_skipped = 0, tsdf_skipped = 0;  // 밀려서 points 로 못 낸 장 · TSDF 에 못 쌓은 장
    std::size_t body_shapes = 0;  // 자기 몸 모양 수 (robot_description 에서)
    std::size_t body_points = 0;  // 마지막 장에서 자기 몸이라 버린 점
    std::size_t mesh_triangles = 0;  // 마지막 표면 메시의 삼각형 (메시를 받는 쪽이 있을 때)
    std::size_t mesh_filled_triangles = 0;  // 그중 fill_holes 로 덮은 것 (본 면이 아니다)
    double mesh_filled_area = 0.0;          // 그 넓이 (m²)
    bool mesh_busy = false;                 // 메시를 만드는 중
    double mesh_stamp = 0.0, mesh_ms = 0.0;  // 마지막 메시가 담은 구름의 시각 · 만드는 데 걸린 시간
    double integrate_ms = 0.0, surface_ms = 0.0;       // 마지막 한 장 쌓기 · 표면 내기 (물체 · 메시까지)
    std::size_t history_shots = 0, history_bytes = 0;  // loop 뒤에 다시 쌓으려고 갖고 있는 장
    bool reintegrating = false;                        // 고친 자세를 받아 다시 쌓는 중 (화면은 아직 옛 지도)
    std::uint64_t reintegrations = 0;                  // 다시 쌓은 횟수 · 마지막에 걸린 시간
    double reintegration_s = 0.0;
    // 바닥 (object_boxes FloorInfo): 잰 칸 수 · 가장 높은 · 낮은 칸 바닥 (m) — 1 cm 넘게 벗어나면 바닥이 떴다 · 꺼졌다
    std::size_t floor_cells = 0;
    double floor_highest = 0.0, floor_lowest = 0.0;
    // floor_fit (실기): 마지막 보정의 카메라 높이 변화 (m) · 기울기 (도), 보정을 못 찾은 장 수 (바닥이 안 보였거나 6° 넘음)
    bool floor_fit = false;
    double floor_fit_dz = 0.0, floor_fit_tilt_deg = 0.0;
    std::uint64_t floor_fit_misses = 0;
  };

  // parameters: 위 파라미터의 시작 값 (예: {"voxel_size", 0.03}). package:// 메시는 context.packages() 로 찾는다
  explicit PointCloudReconstructionNode(srf_engine::Context& context, std::string name = "point_cloud_reconstruction",
                                        std::map<std::string, srf_engine::ParamValue> parameters = {});
  ~PointCloudReconstructionNode() override;
  PointCloudReconstructionNode(const PointCloudReconstructionNode&) = delete;
  PointCloudReconstructionNode& operator=(const PointCloudReconstructionNode&) = delete;

  [[nodiscard]] Stats stats() const;
  // 표면 메시 (TsdfMap::mesh — 꼭짓점마다 카메라 색) 를 만들 때마다 받는다 (메시 스레드에서, 많아야 mesh_period 에 한 번, 기본 1 초). 받는 쪽이 있을 때만 만든다.
  //   같은 프로세스의 화면용 — 다른 프로세스는 mesh_topic 으로. nullptr 로 끊는다 — 끊은 뒤엔 부르지 않는다 (부르는 중이면 끝날 때까지 기다린다)
  using MeshListener = std::function<void(std::shared_ptr<const TsdfMesh>)>;
  void set_mesh_listener(MeshListener listener);
  // 다시 만든 세계 (TSDF) 를 비운다 — 다음 장부터 처음부터 쌓는다 (object-detector 창의 초기화 버튼)
  void reset();
  // 받아 둔 구름을 points 로 다 낼 때까지 (받는 쪽이 inline 이면 그 처리까지) — 재생에서 다음 장을 주기 전에 부른다. seconds 안에 못 끝내면 false
  [[nodiscard]] bool wait_points(double seconds);

 private:
  void on_cloud(const srf_engine::msgs::PointCloud2& cloud);
  void publish_status();  // diagnostics: 밀려서 버린 장
  void points_loop();
  void integrate_loop();
  [[nodiscard]] bool mesh_wanted();
  [[nodiscard]] bool mesh_subscribed();
  [[nodiscard]] bool mesh_due();
  void request_mesh(const TsdfMap& map, double stamp);
  void mesh_loop();
  double publish_surface(const TsdfMap& map, double stamp, double integrate_ms);
  void clear_with(const srf_engine::msgs::PointCloud2& cloud, TsdfMap& map);  // 360° 클라우드를 정육면체 여섯 면으로 나눠 비우기만

  std::string map_frame_;
  srf_engine::Parameter<double> occluded_clear_m_;  // 다시 본 화각: 이번 표면보다 이만큼 안쪽 뒤의 옛 칸을 지운다 (0 = 안 한다)
  srf_engine::Parameter<double> clear_miss_range_m_, clear_miss_min_deg_, clear_miss_max_deg_, clear_miss_ring_deg_;
  srf_engine::Parameter<double> voxel_size_, truncation_, max_weight_, decay_half_life_, depth_noise_, clear_range_m_, max_range_m_, integrate_period_, mesh_period_;
  srf_engine::Parameter<double> min_weight_, min_view_angle_deg_;  // 표면으로 낼 가중치 하한 · 끝에서 늘어진 점을 버리는 각
  srf_engine::Parameter<bool> weight_by_range_;                    // 측정 가중치 1 / 거리² × cos
  srf_engine::Parameter<std::string> odom_frame_;
  srf_engine::Parameter<double> odom_timeout_;
  srf_engine::Parameter<std::int64_t> smooth_;  // 표면 (바닥 · 물체 상자 · surface 토픽) 과 메시를 다듬는 번 수 (smooth_surface · smooth_mesh)
  srf_engine::Parameter<double> smooth_lambda_, smooth_mu_;  // Taubin 당김 · 되밈
  srf_engine::Parameter<bool> floor_fit_;  // 장마다 바닥을 z = 0 · 수평으로 맞춘다 (floor_fit.hpp) — 실기 카메라 자세 기울기
  srf_engine::Parameter<std::string> device_;
  srf_engine::Parameter<bool> enable_reintegration_;       // loop 뒤 고친 자세 (map_path) 로 다시 쌓는다
  srf_engine::Parameter<double> reintegration_memory_mb_;  // 그러려고 갖고 있는 장들의 상한
  srf_engine::Parameter<std::string> base_frame_;          // map_path 의 자세가 가리키는 frame (cartographer 의 tracking_frame)
  srf_engine::Parameter<std::string> fill_holes_;  // 보여 주는 메시의 구멍: none · full (closed_mesh) · 지름 m (fill_holes)
  srf_engine::Parameter<std::string> mesher_;  // 표면 메시 방법 (surface_mesher.hpp): surface_nets · marching_cubes
  srf_engine::Parameter<double> self_filter_padding_;
  srf_tf::Buffer tf_buffer_;
  std::unique_ptr<srf_tf::TransformListener> tf_listener_;
  srf_engine::Publisher<srf_engine::msgs::MapMarkers> objects_publisher_;
  srf_engine::Publisher<srf_engine::msgs::PointCloud2> surface_publisher_;
  srf_engine::Publisher<srf_engine::msgs::PointCloud2> points_publisher_;
  srf_engine::Publisher<srf_engine::msgs::MapMarkers> floor_publisher_;
  srf_engine::Publisher<srf_engine::msgs::nvblox_msgs::Mesh> mesh_publisher_;

  mutable std::mutex mutex_;  // 아래 전부
  std::shared_ptr<const MapMask> map_mask_;
  std::shared_ptr<const TsdfSurface> loaded_surface_;  // 불러온 지도의 3D 표면 (없으면 nullptr)
  std::string slam_mode_;  // 마지막 slam_status (slam_status_topic 이 "" 이면 늘 "")
  std::shared_ptr<const std::vector<BodyShape>> body_;  // 자기 몸 모양 (robot_description)
  std::optional<srf_engine::msgs::PointCloud2> pending_;  // points 로 낼 다음 클라우드 (points_worker_ 에 넘긴다)
  bool points_busy_ = false;                              // points_worker_ 가 한 장을 내는 중
  std::deque<srf_engine::msgs::PointCloud2> pending_tsdf_;  // 쌓을 클라우드, 오래된 것부터 (worker_ 에 넘긴다, 자기 몸을 뺀 것)
  std::optional<srf_engine::msgs::PointCloud2> pending_clear_;  // 비우기만 할 다음 클라우드 (clear_cloud_topic)
  std::optional<srf_engine::msgs::Path> pending_path_;  // loop 를 닫아 고친 자세들 (map_path)
  double last_cleared_ = -1.0;
  double last_integrated_ = -1.0;
  bool closing_ = false;
  bool reset_ = false;
  Stats stats_;
  std::condition_variable cv_;
  std::mutex listener_mutex_;  // mesh_listener_ (부르는 동안도 잡는다)
  MeshListener mesh_listener_;
  struct MeshJob {  // worker_ 가 떠 준 칸들
    TsdfVoxels voxels;
    std::vector<std::array<int, 3>> redo;    // 새로 쓸 블록. 비었으면 전체
    std::shared_ptr<const FreeSpace> space;  // fill_holes 가 full 일 때만
    bool publish = false;                    // 토픽을 구독한 쪽이 있다
    bool clear = false;                      // 아무도 안 받다가 처음이다: 전체를, 받는 쪽이 갖고 있던 것을 버리게
    std::string mesher;
    double stamp = 0.0, fill = 0.0, lambda = 0.5, mu = -0.53;
    int smooth = 0;
  };
  std::optional<MeshJob> mesh_job_;  // (mutex_)
  bool mesh_clear_ = false;          // 화면의 면을 비우고 처음부터 (mutex_)
  struct ShownMesh {  // 토픽으로 낸 것을 다 받은 화면이 갖고 있을 면 = get_mesh 의 답. 구독한 쪽이 없으면 비운다
    struct Block {
      srf_engine::msgs::nvblox_msgs::MeshBlock mesh;
      std::uint64_t look = 0;
      std::size_t filled = 0;  // 채운 삼각형
    };
    std::map<std::array<std::int32_t, 3>, Block> blocks;
    srf_engine::msgs::Header header;
    float block_size_m = 0.0F;
    std::uint32_t seq = 0;  // 마지막으로 낸 메시지
  } shown_;
  mutable std::mutex shown_mutex_;
  bool mesh_published_ = false;  // 마지막 메시를 토픽으로도 냈다 (worker_ 만)
  std::string mesh_fill_text_, mesh_look_;      // 마지막 메시의 fill_holes · 만드는 방법 모두 (worker_ 만)
  std::uint64_t mesh_revision_ = 0;             // 마지막 메시가 담은 지도 (TsdfMap::revision), 0 = 다음은 전체 (worker_ 만)
  SurfaceCache surface_cache_;                  // (worker_ 만)
  double mesh_at_ = -1e9;  // 마지막으로 메시를 낸 클라우드 시각 (worker_ 만)
  std::uint64_t reported_skips_ = 0;  // 지난 진단의 points_skipped (publish_status 만)
  std::thread points_worker_;
  std::thread mesh_worker_;  // 메시 만들기 · 내기
  std::thread worker_;  // TSDF 쌓기 (장마다 수십만 칸 — executor 를 막지 않게)

  // 마지막: 먼저 소멸해 콜백이 위의 것을 건드리지 못하게
  srf_engine::Subscription<srf_engine::msgs::OccupancyGrid> map_subscription_;
  srf_engine::Subscription<srf_engine::msgs::String> description_subscription_;
  srf_engine::Subscription<srf_engine::msgs::PointCloud2> cloud_subscription_;
  srf_engine::Subscription<srf_engine::msgs::PointCloud2> loaded_surface_subscription_;
  srf_engine::Subscription<srf_engine::msgs::String> slam_status_subscription_;
  srf_engine::Subscription<srf_engine::msgs::PointCloud2> clear_subscription_;
  srf_engine::Subscription<srf_engine::msgs::Path> map_path_subscription_;
};

}  // namespace srf_point_cloud_reconstruction
