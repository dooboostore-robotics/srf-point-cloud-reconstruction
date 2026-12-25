[English](architecture.md) · 한국어

# 구조

> **요약**: 서로 기대지 않는 노드 셋이고, 저마다 자기 스레드와 자기 지도를 갖는다: `point_cloud_reconstruction` (화면의 3D 지도), `esdf` (팔 계획기에 줄 거리), `gaussian_splatting` (사진 같은 모습). 파라미터와 토픽은 [README](../README_KO.md) 에 있다.

## 부분

```mermaid
flowchart LR
    C["점구름"] --> SF["로봇의 몸<br/>빼기"]
    SF --> PO["points"]
    SF --> T["TSDF 지도"]
    SF --> H["갖고 있는<br/>점구름"]
    MP["map_path"] --> H
    H -- "다시 쌓기" --> T
    T --> SU["표면,<br/>바닥, 물체"]
    T --> ME["메시"]
```

| 부분 | 코드 | 하는 일 |
|---|---|---|
| point_cloud_reconstruction | `nodes/point_cloud_reconstruction_node.cpp` | 토픽과 일하는 스레드 셋 |
| TSDF 지도 | `tsdf_map`, `tsdf_cpu`, `tsdf_opencl` | 칸마다의 거리와 무게, 8 × 8 × 8 블록으로. CPU 나 GPU 에서 |
| 표면 | `surface_cache`, `surface_mesher` | 고르게 한 점과 메시. 바뀐 블록만 다시 한다 |
| 구멍 | `free_space` | 비었다고 본 공간. `fill_holes: "full"` 에 쓴다 |
| 바닥, 물체 | `floor_fit`, `object_boxes` | 바닥에 맞춰 자세의 수평을 잡고, 그 위에 선 것의 상자를 낸다 |
| 갖고 있는 점구름 | `cloud_history` | 압축한 점구름과 그 자세. loop 뒤에 고친 자세로 옮긴다 |
| esdf | `nodes/esdf_node.cpp`, `esdf`, `esdf_opencl` | `odom` 에 쌓는 자기 TSDF. 상자 안의 칸을 나누고 거리를 셈한다 |
| gaussian_splatting | `nodes/gaussian_splatting_node.cpp` | 자세가 있는 또렷한 사진을 골라 배운다 |
| 스플랫 | `splat_trainer`, `splat_tiles`, `splat_cpu`, `splat_opencl`, `splat_map` | 그리기, 기울기, 배우기, `.ply` |

## 스레드

```mermaid
flowchart LR
    subgraph R["point_cloud_reconstruction"]
        S["strand:<br/>콜백"] -- "가장 새 점구름" --> P["점 스레드"]
        P -- "25 장 큐" --> I["쌓기 스레드"]
        I -- "칸의 사본" --> M["메시 스레드"]
    end
```

- **strand**: `integrate_period` 가 지났으면 점구름을 받고, 그 밖에는 아무것도 하지 않는다. 점 스레드가 아직 바쁘면 기다리던 점구름을 새것으로 바꾼다 (`points_skipped`).
- **점 스레드**: 로봇의 몸을 빼고, `odom` 자세를 기다려 `points` 를 낸다. SLAM 이 이 토픽으로 살기 때문에 TSDF 를 절대 기다리지 않는다.
- **쌓기 스레드**: TSDF 지도와 갖고 있는 점구름의 주인이다. 표면 · 바닥 · 물체도 낸다. 큐가 차면 가장 오래된 점구름을 버린다 (`tsdf_skipped`).
- **메시 스레드**: 사본으로 메시를 만들어 낸다. 한 번에 하나씩.
- `esdf` 에는 가장 새 점구름을 쌓는 스레드가 하나 있다. `get_esdf_and_gradient` 는 부른 쪽 스레드에서 돌고, 점구름을 쌓는 동안은 기다린다.
- `gaussian_splatting` 에는 사진 · 배우기 · 그리기를 하는 스레드가 하나 있다. `save` 는 부른 쪽 스레드에서 돌고, 하고 있는 한 걸음만 기다린다.

## 흐름

loop 가 닫히고, 새 점구름이 계속 오는 동안 지도를 다시 쌓는다:

```mermaid
sequenceDiagram
    participant S as SLAM
    participant I as 쌓기 스레드
    participant M as 메시 스레드
    participant V as 뷰어
    S->>I: map_path (고친 자세)
    alt 1 cm 나 0.3° 넘게 옮겨진 점구름이 없음
        Note over I: 할 일 없음
    else
        loop 갖고 있는 점구름이 다 들어갈 때까지
            I->>I: 새 점구름은 앞 지도에
            I->>I: 갖고 있는 점구름 5 – 10 장은 둘째 지도에
            I->>V: 앞 지도의 표면
        end
        I->>I: 바꿔 끼우기: 둘째 지도가 지도가 된다
        I->>V: map_surface, 바닥, 물체
        I->>M: 모든 칸의 사본
        M->>V: 메시
    end
```

그 사이에 또 닫힌 loop 는 바꿔 끼울 때까지 기다린다. `enable_reintegration` 이 꺼져 있으면 점구름을 갖고 있지 않고, 지도는 있던 그대로 남는다.

어느 단계에서든 GPU 가 실패하면 지도를 읽어 와 CPU 에서 이어 간다. 읽어 올 수 없으면 갖고 있는 점구름으로 똑같이 다시 쌓고, 다 될 때까지 표면을 내지 않는다.

## 상태

`point_cloud_reconstruction`:

```mermaid
stateDiagram-v2
    state "비어 있음" as Empty
    state "쌓는 중" as Building
    state "다시 쌓는 중" as Rebuilding
    [*] --> Empty
    Empty --> Building: 자세가 있는 첫 점구름
    Building --> Rebuilding: loop 가 닫힘, 또는 GPU 가 지도를 잃음
    Rebuilding --> Building: 갖고 있는 점구름이 다 들어감
    Building --> Empty: reset, slam_status 바뀜, 지도 불러옴
    Rebuilding --> Empty: reset, slam_status 바뀜, 지도 불러옴
```

`slam_status` 가 `idle` 인 동안에는 비어 있음 (Empty) 에 머문다: 점구름을 무시하고, 불러온 표면은 숨긴다.

`gaussian_splatting`:

```mermaid
stateDiagram-v2
    state "기다림" as Waiting
    state "배우는 중" as Training
    state "다 됨" as Done
    state "멈춤" as Stopped
    [*] --> Waiting
    Waiting --> Training: 자세가 있는 또렷한 사진
    Training --> Done: 사진마다 200 걸음을 다 함
    Done --> Training: 새 사진, 남은 걸음 있음
    Training --> Stopped: 계산 실패
    Stopped --> Waiting: reset, slam_status 바뀜
    Training --> Waiting: reset, slam_status 바뀜
```

- **배우는 중 (Training)**: 사진이 오는 동안에는 시간의 `gpu_share` 만큼, 그 뒤에는 시간을 모두 쓴다.
- **다 됨 (Done)**: 모두 합쳐 `steps` 를 채운 뒤라면 끝이다. 그 뒤의 사진은 배우지 않는다.
- **멈춤 (Stopped)**: GPU 메모리를 돌려준다. 배운 것은 여전히 저장할 수 있다.

## 메시지

이 저장소는 메시지를 정의하지 않는다. `nvblox_msgs/Mesh` 와 `nvblox_msgs/srv/EsdfAndGradients` (`srf_engine/msgs/nvblox_msgs.hpp`), `srf_msgs/MapMarkers` 는 [srf-engine](https://github.com/dooboostore-robotics/srf-engine) 에 있다. `Mesh` 의 `seq` 는 원래 메시지에 더한 것이고, `colors` 의 alpha 는 면이 어디서 왔는지를 알린다:

| Alpha | 면 |
|---|---|
| 1.0 | 본 것 |
| 0.5 | `fill_holes` 가 메운 것 |
| 0.9 | 불러온 지도의 것 |
| 0.4 | 불러온 지도의 메운 것 |

마지막 둘은 이 노드가 아니라 [srf-map](https://github.com/dooboostore-robotics/srf-map) 의 map_server 가 보낸다.
