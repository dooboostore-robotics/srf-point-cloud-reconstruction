English · [한국어](architecture_KO.md)

# Architecture

> **Summary**: Three independent nodes, each with its own threads and its own map: `point_cloud_reconstruction` (the 3D map on screen), `esdf` (distances for an arm planner) and `gaussian_splatting` (photo-like appearance). Parameters and topics are in the [README](../README.md).

## Parts

```mermaid
flowchart LR
    C["cloud"] --> SF["remove the<br/>robot's body"]
    SF --> PO["points"]
    SF --> T["TSDF map"]
    SF --> H["kept clouds"]
    MP["map_path"] --> H
    H -- "rebuild" --> T
    T --> SU["surface,<br/>floor, objects"]
    T --> ME["mesh"]
```

| Part | Code | What it does |
|---|---|---|
| point_cloud_reconstruction | `nodes/point_cloud_reconstruction_node.cpp` | Topics and the three worker threads |
| TSDF map | `tsdf_map`, `tsdf_cpu`, `tsdf_opencl` | Distance and weight per voxel, in blocks of 8 × 8 × 8, on the CPU or the GPU |
| surface | `surface_cache`, `surface_mesher` | Smoothed points and mesh; redoes only the blocks that changed |
| holes | `free_space` | The space seen to be empty, for `fill_holes: "full"` |
| floor, objects | `floor_fit`, `object_boxes` | Levels the pose on the floor; boxes of what stands on it |
| kept clouds | `cloud_history` | Packed clouds with their poses, moved to the corrected ones after a loop |
| esdf | `nodes/esdf_node.cpp`, `esdf`, `esdf_opencl` | Own TSDF in `odom`; labels the cells of a box and computes the distances |
| gaussian_splatting | `nodes/gaussian_splatting_node.cpp` | Picks sharp photos with a pose and trains |
| splats | `splat_trainer`, `splat_tiles`, `splat_cpu`, `splat_opencl`, `splat_map` | Drawing, gradients, training, the `.ply` |

## Threads

```mermaid
flowchart LR
    subgraph R["point_cloud_reconstruction"]
        S["strand:<br/>callbacks"] -- "latest cloud" --> P["points thread"]
        P -- "queue of 25" --> I["integrate thread"]
        I -- "copy of voxels" --> M["mesh thread"]
    end
```

- **strand**: takes a cloud if `integrate_period` has passed, and nothing more. If the points thread is still busy the waiting cloud is replaced (`points_skipped`).
- **points thread**: removes the robot's body, waits for the `odom` pose, publishes `points`. SLAM lives on this topic, so it never waits for the TSDF.
- **integrate thread**: owns the TSDF map and the kept clouds; also publishes surface, floor and objects. When its queue is full the oldest cloud is dropped (`tsdf_skipped`).
- **mesh thread**: builds and publishes the mesh from a copy, one at a time.
- `esdf` has one thread that integrates the newest cloud; `get_esdf_and_gradient` runs on the thread of the caller and waits while a cloud is integrated.
- `gaussian_splatting` has one thread for photos, training and drawing. `save` runs on the thread of the caller and waits for the step in progress only.

## Flow

A loop is closed, and the map is rebuilt while new clouds keep coming:

```mermaid
sequenceDiagram
    participant S as SLAM
    participant I as integrate thread
    participant M as mesh thread
    participant V as viewer
    S->>I: map_path (corrected poses)
    alt no kept cloud moved by 1 cm or 0.3°
        Note over I: nothing to do
    else
        loop until all kept clouds are in
            I->>I: new cloud into the old map
            I->>I: 5 to 10 kept clouds into a second map
            I->>V: surface of the old map
        end
        I->>I: swap: the second map is the map
        I->>V: map_surface, floor, objects
        I->>M: copy of all voxels
        M->>V: mesh
    end
```

A loop that closes meanwhile waits until the swap. With `enable_reintegration` off nothing is kept and the map stays as it was.

If the GPU fails during any step, the map is read back and goes on on the CPU. If it cannot be read, the same rebuild starts from the kept clouds and no surface is published until it is done.

## States

`point_cloud_reconstruction`:

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty --> Building: first cloud with a pose
    Building --> Rebuilding: loop closed, or the GPU lost the map
    Rebuilding --> Building: all kept clouds are in
    Building --> Empty: reset, slam_status changed, map loaded
    Rebuilding --> Empty: reset, slam_status changed, map loaded
```

While `slam_status` is `idle` it stays Empty: clouds are ignored and a loaded surface is hidden.

`gaussian_splatting`:

```mermaid
stateDiagram-v2
    [*] --> Waiting
    Waiting --> Training: a sharp photo with a pose
    Training --> Done: 200 steps per photo done
    Done --> Training: new photo, steps left
    Training --> Stopped: the computation failed
    Stopped --> Waiting: reset, slam_status changed
    Training --> Waiting: reset, slam_status changed
```

- **Training** uses `gpu_share` of the time while photos arrive, all of it afterwards.
- **Done** after `steps` in total is final: later photos are not learned.
- **Stopped** gives the GPU memory back. What was learned can still be saved.

## Messages

This repository defines no message. `nvblox_msgs/Mesh` and `nvblox_msgs/srv/EsdfAndGradients` (`srf_engine/msgs/nvblox_msgs.hpp`) and `srf_msgs/MapMarkers` are defined in [srf-engine](https://github.com/dooboostore-robotics/srf-engine). In `Mesh`, `seq` is an addition to the original message, and the alpha of `colors` tells where a face comes from:

| Alpha | Face |
|---|---|
| 1.0 | seen |
| 0.5 | filled by `fill_holes` |
| 0.9 | from a loaded map |
| 0.4 | filled, from a loaded map |

The last two are sent by map_server of [srf-map](https://github.com/dooboostore-robotics/srf-map), not by this node.
