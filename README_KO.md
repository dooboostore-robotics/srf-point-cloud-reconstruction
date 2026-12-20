[English](README.md) · 한국어

# srf-point-cloud-reconstruction — 포인트 클라우드로 3D 재구성

> **요약**: nvblox와 같은 자리의 srf 로봇용 3D 재구성 라이브러리입니다. **point_cloud_reconstruction** node는 카메라의 포인트 클라우드와 TF로 **TSDF** 지도를 쌓고(cpu, 또는 OpenCL로 GPU에서), URDF로 로봇 자기 몸을 매 클라우드에서 빼며, 다시 만든 표면과 **바닥 위 물체를 3D 마커**(`MapMarkers`)로 publish합니다. 아무것도 그리지 않고 뷰어 · 시뮬레이터도 모릅니다 — 그리는 것은 이 라이브러리를 쓰는 애플리케이션입니다. 메시는 같은 프로세스의 리스너(`set_mesh_listener`)가 있을 때만 만듭니다.

![이 라이브러리가 publish한 것을 그리는 object-detector(srf-examples recycling-ws): 로봇의 포인트 클라우드로 다시 만든 TSDF 표면, 로봇 모델, lidar 점, 바닥 위 물체를 둘러싼 3D 상자](docs/images/object-detector-tsdf-objects.png)

*이 라이브러리 위에 만든 [srf-examples](https://github.com/dooboostore-robotics/srf-examples)(recycling-ws)의 object-detector 앱. 회색 복셀은 로봇의 RealSense 클라우드로 다시 만든 TSDF 표면(`map_surface`), 노란 상자는 바닥 위 물체(`point_cloud_reconstruction/objects`), 빨간 점은 지도에 맞춘 lidar입니다. 상태 표시줄은 node의 `stats()`입니다: `mps: Apple M1 Max`에서 도는 TSDF, 블록, 표면 칸, 물체, 쌓은 클라우드 수.*

[srf 패밀리](https://github.com/dooboostore-robotics/srf#the-srf-family)의 일부입니다: 정적 라이브러리 하나 `srf_point_cloud_reconstruction`(CMake target `srf_point_cloud_reconstruction::srf_point_cloud_reconstruction`)이며 [srf-engine](https://github.com/dooboostore-robotics/srf-engine)과 [srf-tf](https://github.com/dooboostore-robotics/srf-tf) 위에 만들어졌습니다. srf에서 nvblox(depth로 TSDF + 장애물)의 자리를 채웁니다.

| 구성 요소 | 헤더 |
|---|---|
| point_cloud_reconstruction node: `PointCloudReconstructionNode` | [`srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp`](include/srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp) |
| `TsdfMap`, `TsdfOptions`, `TsdfSurface` — 블록 단위 희소 TSDF, cpu 또는 OpenCL | [`srf_point_cloud_reconstruction/tsdf_map.hpp`](include/srf_point_cloud_reconstruction/tsdf_map.hpp) |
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
| 출력 | `map_surface` | `sensor_msgs/PointCloud2` | `map` 좌표의 TSDF 표면, 표면 칸마다 점 하나(그 칸에 떨어진 측정점의 평균 자리와 색) |
| 출력 | `points` | `sensor_msgs/PointCloud2` | 자기 몸을 뺀 이번 장(센서 좌표, 그 장의 시각). 위치 추정([srf-cartographer](https://github.com/dooboostore-robotics/srf-cartographer))의 입력 |
| 출력 | `point_cloud_reconstruction/floor` | `srf_msgs/MapMarkers` | 바닥을 잰 칸(20 cm)마다 마커 하나: `kind` `"floor"`, 칸 가운데와 그 바닥 높이 |

물체 마커: `name` `object_<n>`(메시지 하나 안에서만 고유), `kind` `"object"`, `frame_id` `map`, `owner` node 이름, `properties` `points`(표면 칸 수), `persistent` false. `pose.position`은 상자 가운데(z는 높이 중간)이고 축은 길이 순서입니다 — **local x = 장축**(길이 / 폭 / 높이 중 가장 긴 쪽: 세워진 캔은 장축이 위아래), local y = 가운데 축, **local z = 짧은 축**. `scale`도 같은 순서의 길이(x ≥ y ≥ z, m)이므로 장축 방향은 `rotate(pose.orientation, (1, 0, 0))`, 그 길이는 `scale.x`입니다. 클라우드를 쌓을 때마다 전체를 다시 publish합니다.

**자기 몸 거르기.** ROS `robot_body_filter`와 같은 방식: URDF 링크마다 충돌 모양(상자, 원기둥, 구; 메시는 STL의 외곽 상자)을 클라우드 시각의 그 링크 TF에 놓고, 그 안(+ `self_filter_padding`)에 든 점을 쌓기 전에 버립니다 — 베이스, 팔, 그리퍼 손가락이 어디에 있든. 링크마다 설정할 것은 없습니다: URDF가 링크를 알려 주고 `robot_state_publisher`([srf-tf](https://github.com/dooboostore-robotics/srf-tf))가 그 TF를 냅니다. `package://<패키지>/<경로>` 메시는 `<package_path>/<패키지>/<경로>`에서 찾고, 읽지 못한 메시는 경고를 남기고 뺍니다.

**파라미터**(기본값. 시작 값은 생성자의 `parameters`나 `Context::Options::parameters`로, 실행 중에는 파라미터 service로):

| 파라미터 | 기본값 | |
|---|---|---|
| `cloud_topic` · `map_topic` · `description_topic` | `camera/depth/color/points` · `map` · `robot_description` | 입력 (읽기 전용) |
| `floor_topic` · `loaded_surface_topic` · `slam_status_topic` · `clear_cloud_topic` | `point_cloud_reconstruction/floor` · `map_surface_loaded` · `""` · `""` | `""` = 구독 안 함 (읽기 전용) |
| `objects_topic` · `surface_topic` · `points_topic` | `point_cloud_reconstruction/objects` · `map_surface` · `points` | 출력 (읽기 전용) |
| `map_frame` | `map` | TSDF, 표면, 마커의 frame (읽기 전용) |
| `package_path` | `""` | `package://` 메시를 찾는 폴더 (읽기 전용) |
| `self_filter_padding` | 0.02 m | 몸 모양을 이만큼 부풀린다(0 = 자기 몸 거르기 끔) |
| `device` | `auto` | TSDF 계산 장치: `auto`(cuda → gpu → mps → cpu) · `cuda` · `gpu` · `mps` · `cpu`. 못 쓰면 다음 것으로 |
| `voxel_size` | 0.01 m | |
| `truncation` | 0.04 m | 표면 앞뒤로 이만큼까지 거리를 쌓는다 |
| `max_weight` | 20 | 가중치 상한(작을수록 바뀐 세계를 빨리 따라간다) |
| `decay_half_life` | 0 s | 가중치가 반이 되는 시간(0 = 끔) |
| `depth_noise` | 0.005 m | 1 m에서 depth 잡음 σ, 거리²로 커진다(클수록 덜 지운다) |
| `max_range_m` | 3.0 m | 카메라에서 이보다 먼 점은 표면으로 쌓지 않는다 |
| `clear_range_m` | 0 m | 이 거리까지의 먼 점은 그 앞 칸을 비우는 데만 쓴다 (`max_range_m` 이하 = 끔) |
| `occluded_clear_m` | 0 m | 0보다 크면: 다시 본 방향에서 3×3 이웃 측정 모두보다 `truncation`(+ 잡음) 넘게, 이 거리 안쪽 뒤의 옛 칸을 지운다. 얇은 물체의 진짜 뒷면도 앞에서 보는 동안 지워진다 (0 = 끔) |
| `clear_miss_range_m` | 0 m | `clear_cloud_topic` 전용: 라이다에 아무것도 안 맞은 방향도 이 거리까지 비운다 (0 = 끔) |
| `clear_miss_min_deg` · `clear_miss_max_deg` · `clear_miss_ring_deg` | -15 · 15 · 2 | 그때 보는 라이다의 위아래 범위와 줄 간격 |
| `floor_fit` | `false` | 장마다 바닥 평면을 찾아 지도 z = 0 · 수평이 되게 자세를 보정 (기울기 ≤ 6°, 높이 ≤ 12 cm). 바닥이 안 보이면 1 s 안의 마지막 보정을 쓴다 |
| `integrate_period` | 0.2 s | 클라우드를 쌓는 간격 |
| `mesher` | `surface_nets` | 메시 리스너에 주는 메시를 만드는 방법: `surface_nets`(복셀 정육면체마다 꼭짓점 하나, 부드럽고 삼각형이 적다) 또는 `marching_cubes`(0을 지나는 모서리마다 꼭짓점, 모서리에 딱 맞는다). `surface_mesher.hpp`의 `SurfaceMesher` 하위 클래스 |
| `smooth` | 10 | 표면을 Taubin으로 다듬는 횟수 (0 = 복셀 그대로). 바닥 높이·기울기, 물체 상자 높이, surface 토픽, 메시가 모두 다듬은 표면에서 나온다 |
| `smooth_lambda` | 0.5 | 한 번에 점을 이웃 평균 쪽으로 당기는 비율 (0 ~ 1) |
| `smooth_mu` | -0.53 | 당긴 뒤 되미는 비율 (-1 ~ 0). 면이 줄지 않게 \|μ\|를 λ보다 조금 크게 |

토픽·프레임·경로 매개변수는 읽기 전용입니다(ROS 2 `read_only`): `<노드>/set_parameters` 로 바꾸려 하면 거절하고, 노드를 켤 때만 정해집니다. 나머지 매개변수는 바꾸면 바로 적용됩니다.

**메시 리스너.** `set_mesh_listener(MeshListener)`는 토픽이 아니라 같은 프로세스 안의 콜백입니다(아직 메시 메시지 타입이 없습니다). 클라우드를 쌓을 때마다 TSDF 표면 메시(꼭짓점 위치 · 법선 · 카메라 색 · 삼각형, `TsdfMesh`)를 받으며, `mesher` 방법으로 다듬은 표면에서 만듭니다. 리스너가 없으면 메시를 만들지 않습니다. `set_mesh_listener(nullptr)`로 끊습니다.

TSDF 값(`device`, `voxel_size`, `truncation`, `max_weight`, `decay_half_life`, `depth_noise`, `max_range_m`, `clear_range_m`, `occluded_clear_m`)을 바꾸면 지도를 처음부터 다시 쌓습니다. 쌓기는 node 자체의 작업 스레드에서 돌아 executor를 막지 않고, 밀리면 가장 새 클라우드가 이깁니다. `stats()`는 쓰는 장치(예: `"mps: Apple M1 Max"`), TSDF 블록, 표면 칸, 물체, 쌓은 클라우드 수, 몸 모양 수, 마지막 클라우드에서 자기 몸이라 버린 점 수, 메시 삼각형 수, 바닥 칸 수 · 가장 높은 · 낮은 바닥, 마지막 `floor_fit` 보정(높이 변화 · 기울기 · 보정을 못 찾은 장 수)을 돌려줍니다.

```cpp
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"

srf_engine::App app([](srf_engine::Context& context) {
  std::vector<std::unique_ptr<srf_engine::Node>> nodes;
  nodes.push_back(std::make_unique<srf_point_cloud_reconstruction::PointCloudReconstructionNode>(
      context, "point_cloud_reconstruction", std::map<std::string, srf_engine::ParamValue>{{"package_path", std::string("/path/to/description")}}));
  return nodes;
}, network);
```

## 불러온 지도 · SLAM 상태 · 라이다 비우기

- **불러온 3D 지도** (`loaded_surface_topic`): 받으면 쌓던 것을 비우고 바탕으로 깝니다. `map_surface` 에는 새로 쌓은 것 + 그것이 덮지 않는 칸의 불러온 점이 나가며, 불러온 점은 `rgb` 의 맨 위 바이트가 1 입니다. 바닥 · 물체 · 메시는 새로 쌓은 것으로만 만듭니다.
- **SLAM 상태** (`slam_status_topic`): 값이 바뀔 때마다 지도를 비웁니다. `idle` 인 동안은 쌓지 않고, 불러온 표면도 내지 않습니다.
- **라이다 비우기** (`clear_cloud_topic`): 클라우드를 정육면체 여섯 면으로 나눠 광선이 지나간 빈 칸만 고칩니다. 새 칸이나 표면은 만들지 않으며, 카메라로 지도가 만들어진 뒤에만 동작합니다. `integrate_period` 마다 한 장입니다. 검은 · 투명한 면은 '맞은 것 없음' 으로 보일 수 있습니다.

## Node 없이 쓸 수 있는 부품

모두 순수 계산입니다(node, 스레드 없음):

- **`TsdfMap`** (`tsdf_map.hpp`): 블록 단위 희소 TSDF(표면 둘레에만 8×8×8 칸 블록, 블록 목록은 해시, 칸 값은 장치에). KinectFusion / voxblox / nvblox처럼 투영 방식으로, depth 잡음을 고려해 갱신합니다. 옮겨진 물체는 카메라가 그 자리를 꿰뚫어 보면 사라지고, 가려진 칸과 측정이 없는 방향(구멍, 그리퍼, 시야 밖)은 그대로 두며, 멀리 비스듬히 본 표면도 남습니다. `integrate(points, colors, map_from_camera, stamp)`는 카메라 광학 프레임의 점을 받고, `surface(min_weight)`는 표면 칸을, `backend_name()`은 실제로 쓰게 된 장치를 돌려줍니다. GPU가 실패하면 cpu로 바꿔 처음부터 쌓습니다. `mesh(mesher)`는 `SurfaceMesher`(기본값 surface nets)로 표면 메시를 만듭니다.
- **`find_object_boxes`** (`object_boxes.hpp`): 바닥 위에 선 덩어리들의 상자. 바닥 높이는 z = 0으로 두지 않고 다시 만든 바닥에서 그 자리마다(`floor_cell` 칸마다) 잽니다. `max_size`보다 큰 덩어리(벽)와 점이 `min_points`보다 적은 덩어리(잡음)는 빼고, `MapMask`로 2D 지도에 이미 있는 것은 건너뜁니다. `box_pose`는 상자를 위의 마커 pose + scale로 바꿉니다.
- **`body_shapes` / `inside`** (`robot_body.hpp`): URDF의 링크별 충돌 모양과, 여유(padding)를 둔 점-모양 안 판정.
- **`read_cloud` / `make_cloud`** (`cloud_io.hpp`): `PointCloud2` ↔ 점 · 색 배열(rgb는 없어도 됨, 없으면 회색).

## 빌드

srf-engine과 srf-tf를 이 저장소 옆에 두세요(또는 `-DSRF_ENGINE_DIR=` / `-DSRF_TF_DIR=`를 넘기세요. 둘 다 없으면 GitHub에서 한 번 받아옵니다). OpenCL은 없어도 됩니다: 없으면 TSDF는 cpu에서만 돕니다(CMake가 어느 쪽인지 출력합니다).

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
