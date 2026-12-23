[English](README.md) · 한국어

# srf-point-cloud-reconstruction — 포인트 클라우드로 3D 재구성

> **요약**: nvblox와 같은 자리의 srf 로봇용 3D 재구성 라이브러리입니다. **point_cloud_reconstruction** node는 카메라의 포인트 클라우드와 TF로 **TSDF** 지도를 쌓고(cpu, 또는 OpenCL로 GPU에서), URDF로 로봇 자기 몸을 매 클라우드에서 빼며, 다시 만든 표면과 **바닥 위 물체를 3D 마커**(`MapMarkers`)로 publish합니다. 아무것도 그리지 않고 뷰어 · 시뮬레이터도 모릅니다 — 그리는 것은 이 라이브러리를 쓰는 애플리케이션입니다. 메시는 같은 프로세스의 리스너(`set_mesh_listener`)가 있을 때만 만듭니다.

![이 라이브러리가 publish한 것을 그리는 object-detector(srf-examples recycling-ws): 로봇의 포인트 클라우드로 다시 만든 TSDF 표면, 로봇 모델, lidar 점, 바닥 위 물체를 둘러싼 3D 상자](docs/images/object-detector-tsdf-objects.png)

*이 라이브러리 위에 만든 [srf-examples](https://github.com/dooboostore-robotics/srf-examples)(recycling-ws)의 object-detector 앱. 회색 복셀은 로봇의 RealSense 클라우드로 다시 만든 TSDF 표면(`map_surface`), 노란 상자는 바닥 위 물체(`point_cloud_reconstruction/objects`), 빨간 점은 지도에 맞춘 lidar입니다. 상태 표시줄은 node의 `stats()`입니다: `mps: Apple M1 Max`에서 도는 TSDF, 블록, 표면 칸, 물체, 쌓은 클라우드 수.*

[srf 패밀리](https://github.com/dooboostore-robotics/srf#the-srf-family)의 일부입니다: 정적 라이브러리 하나 `srf_point_cloud_reconstruction`(CMake target `srf_point_cloud_reconstruction::srf_point_cloud_reconstruction`)이며 [srf-engine](https://github.com/dooboostore-robotics/srf-engine)과 [srf-tf](https://github.com/dooboostore-robotics/srf-tf) 위에 만들어졌습니다. srf에서 nvblox(depth로 TSDF + 장애물)의 자리를 채웁니다.

| 구성 요소 | 헤더 |
|---|---|
| point_cloud_reconstruction node: `PointCloudReconstructionNode` | [`srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp`](include/srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp) |
| `EsdfNode` (`esdf`) — 팔 둘레의 3D 지도를 계획기에 준다: `<노드>/get_esdf_and_gradient` (`nvblox_msgs/srv/EsdfAndGradients`, 한 프로세스 안에서만). 자기 몸을 뺀 `points` 로 `odom` 에 제 TSDF 를 쌓고, 못 본 칸은 메우지 않고 못 봤다고 준다 | [`srf_point_cloud_reconstruction/nodes/esdf_node.hpp`](include/srf_point_cloud_reconstruction/nodes/esdf_node.hpp) |
| `TsdfMap`, `TsdfOptions`, `TsdfSurface` — 블록 단위 희소 TSDF, cpu 또는 OpenCL | [`srf_point_cloud_reconstruction/tsdf_map.hpp`](include/srf_point_cloud_reconstruction/tsdf_map.hpp) |
| `SplatTrainer`, `Splats`, `write_splats` / `read_splats`, `align_depth` — 가우시안 스플랫: 사진으로 학습(cpu 또는 OpenCL), 그리기, 3DGS `.ply` | [`srf_point_cloud_reconstruction/splat_map.hpp`](include/srf_point_cloud_reconstruction/splat_map.hpp) |
| gaussian_splatting node: `GaussianSplattingNode` | [`srf_point_cloud_reconstruction/nodes/gaussian_splatting_node.hpp`](include/srf_point_cloud_reconstruction/nodes/gaussian_splatting_node.hpp) |
| `find_object_boxes`, `ObjectBox`, `ObjectBoxOptions`, `MapMask`, `box_pose` — 바닥 위 물체 | [`srf_point_cloud_reconstruction/object_boxes.hpp`](include/srf_point_cloud_reconstruction/object_boxes.hpp) |
| `body_shapes`, `inside`, `BodyShape` — URDF에서 얻는 로봇 충돌 모양 (구현은 srf-tf 의 `srf_tf/robot_body.hpp`) | [`srf_point_cloud_reconstruction/robot_body.hpp`](include/srf_point_cloud_reconstruction/robot_body.hpp) |
| `read_cloud` / `make_cloud` — `PointCloud2` ↔ 점 · 색 배열 (구현은 srf-engine 의 `srf_engine/cloud_io.hpp`) | [`srf_point_cloud_reconstruction/cloud_io.hpp`](include/srf_point_cloud_reconstruction/cloud_io.hpp) |

## Node: `PointCloudReconstructionNode` (`point_cloud_reconstruction`)

| | Topic (기본값) | 타입 | |
|---|---|---|---|
| 입력 | `camera/depth/color/points` | `sensor_msgs/PointCloud2` | x · y · z float32, rgb는 있으면 사용(RealSense / ROS 형식). `integrate_period`마다 한 장 |
| 입력 | TF `map` → 클라우드 frame | | 클라우드를 찍은 시각의 카메라 자세. 없으면 그 클라우드는 건너뜀 |
| 입력 | `map` | `nav_msgs/OccupancyGrid` (latched, 없어도 됨) | 막힌 칸(벽, 아는 장애물, 5 cm 넓혀서) 위의 물체는 뺀다 — 지도에 없는 것만 물체다 |
| 입력 | `robot_description` | URDF (latched, 없어도 됨) | 로봇 자기 몸을 매 클라우드에서 뺀다(아래) |
| 입력 | `map_surface_loaded` | `sensor_msgs/PointCloud2` (latched) | 불러온 지도의 3D 표면. 빈 클라우드 = unload |
| 입력 | `slam_status_topic` (기본 `""` = 끔) | `std_msgs/String` (latched) | SLAM 상태. 바뀔 때마다 쌓던 것을 비운다 |
| 입력 | `clear_cloud_topic` (기본 `""` = 끔) | `sensor_msgs/PointCloud2` | 360° 3D 라이다 (x 앞 · y 왼쪽 · z 위): 비우기만 |
| 출력 | `point_cloud_reconstruction/objects` | `srf_msgs/MapMarkers` | 바닥 위 물체마다 마커 하나 |
| 출력 | `map_surface` | `sensor_msgs/PointCloud2` | `map` 좌표의 TSDF 표면, 표면 칸마다 점 하나(그 칸에 떨어진 측정점의 평균 자리와 색. rgb 0 인 점은 색이 없는 점: 모양만 쌓고, 색이 한 번도 안 온 칸은 회색 160) |
| 출력 | `points` | `sensor_msgs/PointCloud2` | 자기 몸을 뺀 이번 장(센서 좌표, 그 장의 시각). 위치 추정([srf-cartographer](https://github.com/dooboostore-robotics/srf-cartographer))의 입력 |
| 출력 | `point_cloud_reconstruction/floor` | `srf_msgs/MapMarkers` | 바닥을 잰 칸(20 cm)마다 마커 하나: `kind` `"floor"`, 칸 가운데와 그 바닥 높이 |
| 출력 | `point_cloud_reconstruction/mesh` | `nvblox_msgs/Mesh` | 색 있는 면을 8 칸짜리 블록으로, 바뀐 블록만 (`clear` = 갖고 있던 것을 버린다: 아무도 구독하지 않다가 처음, 비운 뒤). 구독한 쪽이 있을 때만 만든다. 색의 alpha 1 = 본 면, 0.5 = `fill_holes` 가 채운 면. `seq` 는 메시지마다 1 씩 는다. `QOS_KEEP_ALL` 로 구독한 다음 `<노드>/get_mesh` (`std_msgs/Empty` → 지금까지의 `nvblox_msgs/Mesh` 전체, 부른 쪽만 받는다) 를 부르고, 답의 `seq` 보다 큰 메시지만 넣는다. `seq` 를 건너뛰었으면 다시 부른다 |

물체 마커: `name` `object_<n>`(메시지 하나 안에서만 고유), `kind` `"object"`, `frame_id` `map`, `owner` node 이름, `properties` `points`(표면 칸 수), `persistent` false. `pose.position`은 상자 가운데(z는 높이 중간)이고 축은 길이 순서입니다 — **local x = 장축**(길이 / 폭 / 높이 중 가장 긴 쪽: 세워진 캔은 장축이 위아래), local y = 가운데 축, **local z = 짧은 축**. `scale`도 같은 순서의 길이(x ≥ y ≥ z, m)이므로 장축 방향은 `rotate(pose.orientation, (1, 0, 0))`, 그 길이는 `scale.x`입니다. 클라우드를 쌓을 때마다 전체를 다시 publish합니다.

**자기 몸 거르기.** ROS `robot_body_filter`와 같은 방식: URDF 링크마다 충돌 모양(상자, 원기둥, 구; 메시는 STL의 외곽 상자)을 클라우드 시각의 그 링크 TF에 놓고, 그 안(+ `self_filter_padding`)에 든 점을 쌓기 전에 버립니다 — 베이스, 팔, 그리퍼 손가락이 어디에 있든. 링크마다 설정할 것은 없습니다: URDF가 링크를 알려 주고 `robot_state_publisher`([srf-tf](https://github.com/dooboostore-robotics/srf-tf))가 그 TF를 냅니다. `package://<패키지>/<경로>` 메시는 App 의 표 (`Context::Options::packages`, `context.packages()`) 로 `packages[<패키지>]/<경로>`에서 찾고, 읽지 못한 메시는 경고를 남기고 뺍니다.

**파라미터**(기본값. 시작 값은 생성자의 `parameters`나 `Context::Options::parameters`로, 실행 중에는 파라미터 service로):

| 파라미터 | 기본값 | |
|---|---|---|
| `cloud_topic` · `map_topic` · `description_topic` | `camera/depth/color/points` · `map` · `robot_description` | 입력 (읽기 전용) |
| `floor_topic` · `loaded_surface_topic` · `slam_status_topic` · `clear_cloud_topic` · `map_path_topic` | `point_cloud_reconstruction/floor` · `map_surface_loaded` · `""` · `""` · `map_path` | `""` = 구독 안 함 (읽기 전용) |
| `objects_topic` · `surface_topic` · `points_topic` · `mesh_topic` | `point_cloud_reconstruction/objects` · `map_surface` · `points` · `point_cloud_reconstruction/mesh` | 출력 (읽기 전용) |
| `enable_objects` · `enable_floor` · `enable_mesh` | `true` | 실행 중에 토픽을 끄고 켠다. `enable_objects` 와 `enable_floor` 를 둘 다 끄면 물체를 찾지도 않는다 |
| `map_frame` | `map` | TSDF, 표면, 마커의 frame (읽기 전용) |
| `self_filter_padding` | 0.02 m | 몸 모양을 이만큼 부풀린다(0 = 자기 몸 거르기 끔) |
| `device` | `auto` | TSDF 계산 장치: `auto`(cuda → gpu → mps → cpu) · `cuda` · `gpu` · `mps` · `cpu`. 못 쓰면 다음 것으로 |
| `voxel_size` | 0.01 m | |
| `truncation` | 0.04 m | 표면 앞뒤로 이만큼까지 거리를 쌓는다 |
| `max_weight` | 20 | 가중치 상한(작을수록 바뀐 세계를 빨리 따라간다) |
| `decay_half_life` | 0 s | 가중치가 반이 되는 시간(0 = 끔) |
| `depth_noise` | 0.005 m | 1 m에서 depth 잡음 σ, 거리²로 커진다(클수록 덜 지운다) |
| `min_weight` | 0.2 | 가중치가 이보다 작은 칸은 표면으로도 메시로도 내지 않는다 |
| `min_view_angle_deg` | 10° | 광선과 이보다 작은 각으로 늘어선 측정은 쌓기 전에 버린다: 물체 끝과 그 뒤 사이로 늘어진 점이다 (laser_filters `ScanShadowsFilter` 와 같은 판정, 0 = 다 쓴다) |
| `weight_by_range` | `true` | 측정의 가중치: `false` = 늘 1, `true` = 1 / 거리² (1 m 안은 1) × 보는 각의 cos. 가까이서 똑바로 본 것이 이긴다. 먼 면이 나오려면 `min_weight` 를 낮춰야 한다 |
| `max_range_m` | 3.0 m | 카메라에서 이보다 먼 점은 표면으로 쌓지 않는다 |
| `clear_range_m` | 0 m | 이 거리까지의 먼 점은 그 앞 칸을 비우는 데만 쓴다 (`max_range_m` 이하 = 끔) |
| `occluded_clear_m` | 0 m | 0보다 크면: 다시 본 방향에서 3×3 이웃 측정 모두보다 `truncation`(+ 잡음) 넘게, 이 거리 안쪽 뒤의 옛 칸을 지운다. 얇은 물체의 진짜 뒷면도 앞에서 보는 동안 지워진다 (0 = 끔) |
| `clear_miss_range_m` | 0 m | `clear_cloud_topic` 전용: 라이다에 아무것도 안 맞은 방향도 이 거리까지 비운다 (0 = 끔) |
| `clear_miss_min_deg` · `clear_miss_max_deg` · `clear_miss_ring_deg` | -15 · 15 · 2 | 그때 보는 라이다의 위아래 범위와 줄 간격 |
| `floor_fit` | `false` | 장마다 바닥 평면을 찾아 지도 z = 0 · 수평이 되게 자세를 보정 (기울기 ≤ 6°, 높이 ≤ 12 cm). 바닥이 안 보이면 1 s 안의 마지막 보정을 쓴다 |
| `integrate_period` | 0.2 s | 클라우드를 쌓는 간격 |
| `enable_reintegration` | `true` | 쌓은 구름을 갖고 있다가 SLAM 이 loop 를 닫으면(`map_path_topic`) 고친 자세로 지도를 통째로 다시 쌓는다. 아래 "loop 뒤 다시 쌓기" |
| `reintegration_memory_mb` | 500 MB | 갖고 있는 구름의 상한. 넘으면 덜 움직인 장부터 뺀다(간격 2 cm · 1°, 그다음 두 배씩). 지나온 곳은 모두 남는다 |
| `base_frame` | `base_footprint` | `map_path_topic` 의 자세가 가리키는 frame (srf-cartographer 의 `tracking_frame`) |
| `mesher` | `surface_nets` | 메시를 만드는 방법: `surface_nets`(복셀 정육면체마다 꼭짓점 하나, 부드럽고 삼각형이 적다) 또는 `marching_cubes`(0을 지나는 모서리마다 꼭짓점, 모서리에 딱 맞는다). `surface_mesher.hpp`의 `SurfaceMesher` 하위 클래스 |
| `fill_holes` | `none` | 메시(`mesh_topic`, 메시 리스너)의 구멍. 글자로 준다 (yaml에서는 따옴표로): `"none"` = 본 면만, `"0.15"` = **지름** 15 cm까지의 구멍을 덮는다 (Open3D의 `hole_size`는 반지름이라 다르다), `"full"` = 방 안의 가려진 곳을 다 덮는다: 카메라가 비었다고 본 공간의 겉면이라(Curless & Levoy 1996) 통로와 문은 그대로 열려 있고, 한 번도 못 본 기둥은 둘레의 바닥 · 책상 높이로 덮는다. 못 본 천장과 벽 바깥에는 면을 만들지 않아 위에서도 방 안이 보인다. 큰 방은 몇 초가 걸리고(11 × 17 m, 3 cm 칸, 바쁜 PC에서 약 5 초) 매번 전체를 새로 만든다. 보여 주는 메시에만 듣는다: surface 토픽, 물체, 바닥에는 덮은 면이 들어가지 않는다. 덮은 삼각형 수와 넓이는 `stats()`에, 어느 삼각형인지는 `TsdfMesh::filled`에 있다. 바꾸면 다음 메시부터 듣고 지도는 그대로다 |
| `fill_holes_initial` | | 읽기 전용: 노드가 켜질 때의 `fill_holes` (화면이 "설정 파일 값" 으로 보인다) |
| `smooth` | 10 | 표면을 Taubin으로 다듬는 횟수 (0 = 복셀 그대로). 바닥 높이·기울기, 물체 상자 높이, surface 토픽, 메시가 모두 다듬은 표면에서 나온다 |
| `smooth_lambda` | 0.5 | 한 번에 점을 이웃 평균 쪽으로 당기는 비율 (0 ~ 1) |
| `smooth_mu` | -0.53 | 당긴 뒤 되미는 비율 (-1 ~ 0). 면이 줄지 않게 \|μ\|를 λ보다 조금 크게 |

**이 셋의 기본값을 정한 숫자** (2026-12-23, 시뮬 교실 11 × 17 m 를 실물에 맞춘 D435 잡음으로 한 바퀴, 참 자세, 3 cm 칸, 고르는 데 쓰지 않은 두 방): 만든 면이 진짜 면의 2 cm 안인 비율 63 → 97 %, 메시 F-score 2 cm 65 → 80, 5 cm 80 → 89. `occluded_clear_m` 까지 1.5 → 0 이면 88 · 95: 다시 본 화각의 뒤를 지우면서 진짜 면도 지우기 때문이다. 정지한 방을 훑을 때는 0, 물건이 움직이는 곳은 켠다. 치운 물건은 꿰뚫어 보면 0 이어도 남지 않지만, 옮긴 물건이 옛 자리를 덮으면 그 속에 옛 면이 남는다. 가까이 1 cm 칸 (물체 넷, 네 번): 네 물체 모두 찾는 것과 크기 오차 6 mm 는 그대로, 없는 물체는 260 → 189 개.

토픽·프레임·경로 매개변수는 읽기 전용입니다(ROS 2 `read_only`): `<노드>/set_parameters` 로 바꾸려 하면 거절하고, 노드를 켤 때만 정해집니다. 나머지 매개변수는 바꾸면 바로 적용됩니다.

**메시.** `mesher` 방법으로 만들어 다듬습니다. 칸의 사본으로 따로 도는 스레드에서, 많아야 1 초에 한 번 만들어서 그동안에도 쌓기와 표면 내기는 이어집니다. 바뀐 블록과 그 둘레만 다시 만들어(표면 점도 같습니다) 3 cm 칸에서는 메시가 카메라보다 대개 0.2–0.8 초 늦습니다(11 × 17 m 방, 바쁜 PC). 1.5 cm 칸은 이 크기의 방에서 따라가지 못합니다: 처음 1 분은 0.2–2 초, 그 뒤는 10 초 안팎입니다. `fill_holes: "full"`과 메시 리스너는 늘 전체를 새로 만듭니다. 다른 프로세스는 `mesh_topic`으로 받고, 같은 프로세스에서는 `set_mesh_listener(MeshListener)`가 만들 때마다 `TsdfMesh` 전체(꼭짓점 위치 · 법선 · 카메라 색 · 삼각형)를 받습니다. 듣는 쪽도 구독한 쪽도 없으면 만들지 않습니다. `set_mesh_listener(nullptr)`로 끊습니다.

TSDF 값(`device`, `voxel_size`, `truncation`, `max_weight`, `decay_half_life`, `depth_noise`, `min_weight`, `min_view_angle_deg`, `weight_by_range`, `max_range_m`, `clear_range_m`, `occluded_clear_m`)을 바꾸면 지도를 처음부터 다시 쌓습니다. `points` 내기와 TSDF 쌓기는 node 자체의 스레드에서 따로 돌아 executor를 막지 않고, TSDF가 바빠도 `points`는 `integrate_period`마다 나갑니다. 쌓기는 한 장에 몇 ms 지만 표면(뽑기 · 다듬기 · 물체)은 방 하나를 쌓으면 1 초쯤 걸립니다: 기다리는 클라우드가 있거나 지난 표면이 `integrate_period`보다 오래 걸렸으면 쌓기만 하고, 표면은 지난번 걸린 시간의 2 배마다(클라우드 시각, 적어도 1 초 간격) 냅니다 — 표면이 차지하는 시간이 절반을 넘지 않습니다. 클라우드가 1 초 끊기면 쌓은 것을 모두 담아 한 번 더 냅니다. 25 장까지 기다리고, 넘치면 오래된 것을 버립니다. 이렇게 버린 수는 `stats()`와 1 초마다 `diagnostics`에 나옵니다(`points_skipped`, `tsdf_skipped`). GPU가 실패하면 거기의 둘째 상태 `<node>: 3D 지도`가 WARN과 까닭을 냅니다: cpu로 옮겨 이었다 · 갖고 있던 구름으로 다시 쌓는 중이다 · 잃었다(`enable_reintegration`이 꺼져 있을 때). 첫째 상태에는 `device`, `blocks`, `surface`, `integrate_ms`, `surface_ms`, `history_shots`, `history_mb`, `reintegrating`, `reintegrations`, `reintegration_s`, `mesh_busy`, `mesh_stamp`(마지막 메시가 담은 클라우드의 시각), `mesh_ms`, `mesh_triangles`, `mesh_filled_triangles` 도 같이 있습니다. `wait_points(초)`는 받은 클라우드를 `points`로 다 낼 때까지 기다립니다 — 재생에서 다음 장을 주기 전에 부릅니다. `stats()`는 쓰는 장치(예: `"mps: Apple M1 Max"`), TSDF 블록, 표면 칸, 물체, 쌓은 클라우드 수, 몸 모양 수, 마지막 클라우드에서 자기 몸이라 버린 점 수, 메시 삼각형 수, 바닥 칸 수 · 가장 높은 · 낮은 바닥, 마지막 `floor_fit` 보정(높이 변화 · 기울기 · 보정을 못 찾은 장 수)을 돌려줍니다.

```cpp
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"

srf_engine::App app([](srf_engine::Context& context) {
  std::vector<std::unique_ptr<srf_engine::Node>> nodes;
  nodes.push_back(std::make_unique<srf_point_cloud_reconstruction::PointCloudReconstructionNode>(
      context, "point_cloud_reconstruction"));
  return nodes;
}, options);  // options.packages = srf_engine::AppConfig::load("configs/app.yaml").packages() — package:// 메시
```

## Node: `GaussianSplattingNode` (`gaussian_splatting`)

걸으며 찍은 색 사진으로 스플랫, 곧 사진 같은 겉모습을 배웁니다. 잰 모양은 `point_cloud_reconstruction`의 표면 · 메시가 맡습니다. App이 만들 때만 돌고, 계산은 자기 스레드에서 합니다.

| | 토픽 (기본값) | 타입 | |
|---|---|---|---|
| 입력 | `camera/color/image_raw` · `camera/depth/image_rect_raw` | `sensor_msgs/Image` | 색은 `rgb8` · `bgr8`(jpeg는 안 됨), 깊이는 `16UC1` |
| 입력 | 그 옆의 `camera_info` 둘 | `sensor_msgs/CameraInfo` | 내부값. 왜곡은 없는 것으로 봅니다 |
| 입력 | TF `map` → `odom` → 색 · 깊이 프레임 | | 사진을 찍은 순간의 자세. 색 – 깊이 사이도 TF라서, 그것이 도면 값이면 몇 px 어긋납니다 |
| 입력 | `map_path` | `nav_msgs/Path` (latched) | loop 뒤 고친 자세: 사진과 스플랫을 옮기고 이어서 배웁니다 |
| 입력 | `slam_status_topic` (기본 `""` = 끔) | `std_msgs/String` (latched) | SLAM 상태. 바뀔 때마다 비우고, `idle`이면 사진을 받지 않습니다 |
| 출력 | `gaussian_splatting/image` | `sensor_msgs/Image` | 마지막 사진 자리에서 본 스플랫 그림. 구독자가 있을 때만 그립니다 |

서비스: `<node>/save`(`std_msgs/String` = `.ply` 경로 → `std_msgs/Bool`), `<node>/reset`(`std_srvs/Trigger`). 저장은 배움이 끝나기를 기다리지 않고 그때까지 배운 것을 적습니다. 안 맞는 사진(크기 · 바이트 · 인코딩)은 그 장만 버립니다(`photos_bad`). 계산이 실패하면(GPU 메모리가 찼다) `reset`까지 멈추고 GPU 메모리를 SLAM과 3D 지도에 모두 돌려주며, `diagnostics`가 ERROR와 까닭을 냅니다. 배운 것은 PC 메모리에 남아 저장됩니다(느립니다: 사진 300장 · 스플랫 50만 개에 28초). 얼마나 배웠는지(`steps` · `steps_total` · `remaining_s`), 사진 · 스플랫 수와 손실은 `diagnostics`와 `stats()`에 있습니다.

| 파라미터 | 기본값 | |
|---|---|---|
| `enable_training` | `true` | 끄면 사진도 안 받고 계산도 멈춥니다. 다시 켜면 이어서 배웁니다 |
| `enable_image` | `true` | 그림 토픽 |
| `gpu_share` | 0.3 | 사진이 오는 동안 쓰는 시간의 몫. OpenCL에는 우선순위가 없어 한 걸음마다 쉬어서 SLAM에 양보합니다. 사진이 `idle_after`(2 s) 끊기면 쉬지 않습니다 |
| `photo_period` · `photo_distance` · `photo_angle_deg` | 0.2 s · 0.05 m · 3° | 새 사진으로 받을 간격. 시간은 꼭 지나야 하고, 거리나 각 하나는 넘게 움직여야 합니다 |
| `max_blur_px` · `exposure` | 5 px · 0.03 s | 노출하는 동안 2 m 앞이 이보다 흐르면 버립니다(TF의 빠르기로 셈) |
| `max_photos` | 300 | 1–1000. 848 × 480 한 장이 장치 메모리 2.5 MB. 차면 새 사진마다 가장 겹친 두 장 가운데 오래된 것을 빼고 계속 배웁니다(`photos_thinned`) |
| `fill_holes` | `"full"` | 저장하는 `.ply`의 구멍. 값은 `point_cloud_reconstruction`의 `fill_holes`와 같습니다(`"none"` · 지름 m · `"full"`). 실행 중에 바꾸면 다음 저장부터 |
| `fill_holes_initial` | | 읽기 전용: 노드가 켜질 때의 `fill_holes` |
| `steps` · `max_splats` · `sh_degree` · `device` | 20000 · 500000 · 1 · `auto` | 읽기 전용. `steps`는 많아야 배우는 걸음입니다: 사진 한 장이 200 걸음을 열어, 서 있는 동안 다 쓰지 않습니다. `steps`를 다 쓴 뒤의 사진은 안 배웁니다(`diagnostics`에 경고). `auto` = cuda → gpu → mps, GPU가 없으면 까닭을 말하고 멈춥니다. cpu는 `cpu`라고 적었을 때만 씁니다 |
| `color_topic` · `depth_topic` · `map_path_topic` · `slam_status_topic` · `image_topic` · `map_frame` · `odom_frame` · `base_frame` | | 읽기 전용 |

**저장할 때 채우기.** `save`는 저장하는 폴더의 지도 면(`surface.ply`)에서 배운 스플랫이 덜 덮은 자리에 불투명한 스플랫을 얹습니다. 배운 사진이 뚫고 본 자리(잰 깊이보다 앞)에는 얹지 않습니다. 그래서 지도를 먼저 저장하고 부릅니다. `"full"`인데 지도의 면이 덜 채워져 있으면 `keyframe_clouds.bin`으로 다시 쌓고, 그것도 없으면 있는 면만 씁니다. 면이 아예 없으면 배운 것만 저장합니다. 얹은 수나 못 얹은 까닭은 로그와 `diagnostics`의 `saved_filled`에 있습니다. 배우는 스플랫은 바뀌지 않습니다.

**잰 것.** D435 848 × 480으로 4 × 4 m 미로를 90초 걸은 녹화 하나, 1.5초 토막으로 뗀 사진 45장(토막 셋, 사진마다 밝기를 맞추고 1 cm 메시가 그린 화소에서): 29.5 dB · SSIM 0.90 · 깊이 차 18 mm. 같은 사진으로 만든 1 cm 메시를 그린 것은 23.0 dB. 배우지 않은 자리에서는 가까운 사진이 0.3 m보다 멀면 약 24 dB로 떨어집니다. 7000 걸음은 28.9 dB입니다. 채우기는 뗀 사진 점수를 0.04–0.26 dB 낮춥니다(화면 전체).

**GPU 메모리**(NVIDIA, 사진 848 × 480, `sh_degree` 1, 프로세스 전체 MiB): 사진 105장 · 스플랫 50만 개 800, 300장 · 50만 개(기본 상한) 1380. 사진 한 장에 약 3, 스플랫 100개에 약 0.08입니다. TSDF는 블록마다 18 KiB이고 버퍼가 두 배씩 늘어납니다: 2100블록 180, 8300 400, 30000 680(미로 한 번 걷기, 3 cm 칸: 4400블록), loop 뒤 다시 쌓는 동안은 블록이 두 배입니다. 다 안 들어가면 `max_photos`부터 줄이세요.

## 불러온 지도 · SLAM 상태 · 라이다 비우기

- **불러온 3D 지도** (`loaded_surface_topic`): 받으면 쌓던 것을 비우고 바탕으로 깝니다. `map_surface` 에는 새로 쌓은 것 + 그것이 덮지 않는 칸의 불러온 점이 나가며, 불러온 점은 `rgb` 의 맨 위 바이트가 1 입니다. 바닥 · 물체 · 메시는 새로 쌓은 것으로만 만듭니다.
- **SLAM 상태** (`slam_status_topic`): 값이 바뀔 때마다 지도를 비웁니다. `idle` 인 동안은 쌓지 않고, 불러온 표면도 내지 않습니다.
- **loop 뒤 다시 쌓기** (`map_path_topic`, `nav_msgs/Path`): SLAM 이 지나온 자세를 고치면, 옛 자세로 쌓은 것은 어긋난 채 남는다(겹벽). 노드는 쌓은 구름을 방향마다 점 하나로 줄여(측정마다 6 바이트, D435 한 장에 약 120 KB) odom 자세와 함께 갖고 있다. 고친 자세가 오고 한 장이라도 1 cm · 0.3° 넘게 옮겨졌으면, 새 구름을 쌓는 사이사이에 고친 자세로 지도를 처음부터 하나 더 쌓고 다 되면 바꾼다. 그때까지 화면에는 옛 지도가 있다. 그동안 또 닫힌 loop 는 그다음에 한다. keyframe 사이의 장은 앞뒤 keyframe 을 따라간다. `clear_cloud_topic` 의 구름은 갖고 있지 않다(라이다만 지운 것은 돌아올 수 있다). 비우기, 새 지도, 불러온 지도는 보관도 비운다.
- **비우기**: 서비스 `<노드>/reset` (`std_srvs/Trigger`).
- **라이다 비우기** (`clear_cloud_topic`): 클라우드를 정육면체 여섯 면으로 나눠 광선이 지나간 빈 칸만 고칩니다. 새 칸이나 표면은 만들지 않으며, 카메라로 지도가 만들어진 뒤에만 동작합니다. `integrate_period` 마다 한 장입니다. 검은 · 투명한 면은 '맞은 것 없음' 으로 보일 수 있습니다.

## Node 없이 쓸 수 있는 부품

모두 순수 계산입니다(node, 스레드 없음):

- **`TsdfMap`** (`tsdf_map.hpp`): 블록 단위 희소 TSDF(표면 둘레에만 8×8×8 칸 블록, 블록 목록은 해시, 칸 값은 장치에). KinectFusion / voxblox / nvblox처럼 투영 방식으로, depth 잡음을 고려해 갱신합니다. 옮겨진 물체는 카메라가 그 자리를 꿰뚫어 보면 사라지고, 가려진 칸과 측정이 없는 방향(구멍, 그리퍼, 시야 밖)은 그대로 두며, 멀리 비스듬히 본 표면도 남습니다. `integrate(points, colors, map_from_camera, stamp)`는 카메라 광학 프레임의 점을 받고, `surface(min_weight)`는 표면 칸을, `backend_name()`은 실제로 쓰게 된 장치를 돌려줍니다. GPU가 실패하면(메모리 부족) 쌓은 것을 읽어 와 cpu에서 잇고 까닭은 `fault()`가 말합니다. 장치에서 읽지도 못하면 `lost()`가 true이고 처음부터 쌓입니다 — 재구성 노드는 갖고 있던 구름으로 다시 쌓습니다. `mesh(mesher)`는 `SurfaceMesher`(기본값 surface nets)로 표면 메시를 만듭니다.
- **`SplatTrainer`** (`splat_map.hpp`): 가우시안 스플랫(3D Gaussian Splatting, Kerbl 2023의 식). `add(photo)`로 사진(rgb8 + 내부값 + 카메라 자세 + 색에 맞춘 깊이)을 넣으면 아직 안 덮인 곳에 깊이로 첫 스플랫을 놓고, `step()`마다 사진 한 장으로 배웁니다. 사진마다 밝기 배율도 같이 배웁니다(자동 노출). 사진 한 장이 200 걸음을 엽니다, 많아야 `steps`까지(`steps_total()`). `thin()`은 가장 겹친 두 사진 가운데 오래된 것을 뺍니다. `move(poses)`는 SLAM이 고친 자세로 사진과 그 사진이 놓은 스플랫을 옮깁니다. `picture(camera, pose)`는 아무 자리에서나 그린 색 · 깊이 · 덮음, `splats()`는 결과, `filled(mesh)`는 그 결과가 덜 덮은 자리에 면을 얹은 것입니다(`filling_splats`). 첫 스플랫을 직접 줄 수도 있습니다: `initial_splats(surface)`는 색 있는 점마다 공 모양 하나, `initial_splats(mesh)`는 메시 꼭짓점마다 납작한 것 하나. `write_splats` / `read_splats`는 표준 3DGS `.ply`이고 값이 그대로 돌아옵니다. `align_depth`는 깊이를 색 화소에 맞춥니다.
- **`find_object_boxes`** (`object_boxes.hpp`): 바닥 위에 선 덩어리들의 상자. 바닥 높이는 z = 0으로 두지 않고 다시 만든 바닥에서 그 자리마다(`floor_cell` 칸마다) 잽니다. `max_size`보다 큰 덩어리(벽)와 점이 `min_points`보다 적은 덩어리(잡음)는 빼고, `MapMask`로 2D 지도에 이미 있는 것은 건너뜁니다. `box_pose`는 상자를 위의 마커 pose + scale로 바꿉니다.
- **`body_shapes` / `inside`** (`robot_body.hpp`): URDF의 링크별 충돌 모양과, 여유(padding)를 둔 점-모양 안 판정.
- **`read_cloud` / `make_cloud`** (`cloud_io.hpp`): `PointCloud2` ↔ 점 · 색 배열(rgb는 없어도 됨, 없으면 회색).

## 빌드

srf-engine과 srf-tf를 이 저장소 옆에 두세요(또는 `-DSRF_ENGINE_DIR=` / `-DSRF_TF_DIR=`를 넘기세요. 둘 다 없으면 GitHub에서 한 번 받아옵니다). OpenCL은 없어도 됩니다: 없으면 TSDF는 cpu에서만 돕니다(CMake가 어느 쪽인지 출력합니다). GPU 장치는 srf-engine이 고릅니다(`srf_engine/compute/opencl_device.hpp`, `SRF_ENGINE_HAS_OPENCL`).

```bash
git clone https://github.com/dooboostore-robotics/srf-engine.git
git clone https://github.com/dooboostore-robotics/srf-tf.git
git clone https://github.com/dooboostore-robotics/srf-point-cloud-reconstruction.git && cd srf-point-cloud-reconstruction
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j 4
ctest --test-dir build --output-on-failure      # srf_point_cloud_reconstruction_tests
```

cpu / GPU 결과 비교 테스트(`tsdf_map_gpu_matches_cpu`)는 OpenCL이 있을 때만 빌드되고, GPU가 없는 기계에서는 스스로 건너뜁니다.

내 프로젝트에서는 srf-engine과 srf-tf 다음에 추가합니다:

```cmake
add_subdirectory(../srf-point-cloud-reconstruction srf_point_cloud_reconstruction)
target_link_libraries(my_robot PRIVATE srf_point_cloud_reconstruction::srf_point_cloud_reconstruction)
```

## 라이선스

MIT — [LICENSE](LICENSE)를 보세요.
