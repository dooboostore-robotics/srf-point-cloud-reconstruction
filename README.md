English · [한국어](README_KO.md)

# srf-point-cloud-reconstruction — 3D reconstruction from point clouds

**Look around. Get the room in 3D.** A depth camera moves, and its points become one colored surface (TSDF), on the CPU or the GPU. [See it on the site](https://dooboostore-robotics.github.io/package/srf-point-cloud-reconstruction).

![Colored 3D surface of a room with a target on the floor](docs/images/front/hero.jpg)

*About 5 m of driving with a simulated depth camera. Black areas have not been seen yet; hole filling is off here.*

| The robot is not in it | Things on the floor | Speed and errors |
|---|---|---|
| Its own arm and body are cut out of every picture, using its URDF. | Whatever stands on the floor becomes a marker with a place, a size and a direction. | Measured with a real D435 on a laptop, not yet on a robot: [Measured](#measured). |

## Try it: what is on the floor?

A floor and a can, made of points. It finds the can:

```text
something at x 0.60, y 0.40, 12 cm high, standing
```

```cpp
#include <cmath>
#include <cstdio>
#include "srf_point_cloud_reconstruction/object_boxes.hpp"

int main() {
  std::vector<std::array<float, 3>> points;
  for (float x = 0; x < 1; x += 0.01F)  // a floor, one point each centimetre
    for (float y = 0; y < 1; y += 0.01F) points.push_back({x, y, 0.0F});
  for (float a = 0; a < 6.28F; a += 0.1F)  // a can standing on it
    for (float z = 0; z < 0.12F; z += 0.01F)
      points.push_back({0.6F + 0.03F * std::cos(a), 0.4F + 0.03F * std::sin(a), z});

  for (const auto& box : srf_point_cloud_reconstruction::find_object_boxes(points))
    std::printf("something at x %.2f, y %.2f, %.0f cm high, %s\n", box.x, box.y,
                100 * box.z_max, box.standing() ? "standing" : "lying");
}
```

The points are made up here. On a robot, `PointCloudReconstructionNode` does this for every picture. Build it as in [Build](#build).

## What is inside

> **Summary**: 3D reconstruction for srf robots, in the spirit of nvblox. The **point_cloud_reconstruction** node builds a **TSDF** map from a camera's point cloud and TF (on the cpu, or on the GPU through OpenCL), removes the robot's own body from every cloud using its URDF, and publishes the rebuilt surface and the **objects on the floor as 3D markers** (`MapMarkers`). It draws nothing and knows nothing about viewers or simulators — the application that uses it does the drawing; it builds a mesh only for an in-process listener (`set_mesh_listener`).

![Mesh of the TSDF surface in the web viewer: a simulated room with a wooden floor, a red and white target and a checkered floor, with black holes where the camera has not looked](docs/images/tsdf-mesh-room.jpg)

*The TSDF surface (`map_surface`) of a simulated room, drawn as a mesh in the web viewer. The simulated RealSense drove about 5 m. Black areas are places the camera has not seen: hole filling is off here.*

Part of the [srf family](https://github.com/dooboostore-robotics/srf#the-srf-family): one static library, `srf_point_cloud_reconstruction` (CMake target `srf_point_cloud_reconstruction::srf_point_cloud_reconstruction`), built on [srf-engine](https://github.com/dooboostore-robotics/srf-engine) and [srf-tf](https://github.com/dooboostore-robotics/srf-tf). Fills the place of nvblox (TSDF + obstacles from depth) for srf.

| Part | Header |
|---|---|
| point_cloud_reconstruction node: `PointCloudReconstructionNode` | [`srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp`](include/srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp) |
| `EsdfNode` (`esdf`) — serves the 3D map around an arm to a planner: `<node>/get_esdf_and_gradient` (`nvblox_msgs/srv/EsdfAndGradients`, in-process only). Builds its own TSDF in `odom` from self-filtered `points`, or from a camera's own cloud (`self_filter_padding`); unseen cells are answered as unseen, never filled | [`srf_point_cloud_reconstruction/nodes/esdf_node.hpp`](include/srf_point_cloud_reconstruction/nodes/esdf_node.hpp) |
| `TsdfMap`, `TsdfOptions`, `TsdfSurface` — block-sparse TSDF, cpu or OpenCL | [`srf_point_cloud_reconstruction/tsdf_map.hpp`](include/srf_point_cloud_reconstruction/tsdf_map.hpp) |
| `SplatTrainer`, `Splats`, `write_splats` / `read_splats`, `align_depth` — Gaussian splats: training from photos (cpu or OpenCL), drawing, the 3DGS `.ply` | [`srf_point_cloud_reconstruction/splat_map.hpp`](include/srf_point_cloud_reconstruction/splat_map.hpp) |
| gaussian_splatting node: `GaussianSplattingNode` | [`srf_point_cloud_reconstruction/nodes/gaussian_splatting_node.hpp`](include/srf_point_cloud_reconstruction/nodes/gaussian_splatting_node.hpp) |
| `find_object_boxes`, `ObjectBox`, `ObjectBoxOptions`, `MapMask`, `box_pose` — objects on the floor | [`srf_point_cloud_reconstruction/object_boxes.hpp`](include/srf_point_cloud_reconstruction/object_boxes.hpp) |
| `body_shapes`, `inside`, `BodyShape` — the robot's collision shapes from its URDF (implemented in srf-tf, `srf_tf/robot_body.hpp`) | [`srf_point_cloud_reconstruction/robot_body.hpp`](include/srf_point_cloud_reconstruction/robot_body.hpp) |
| `read_cloud` / `make_cloud` — `PointCloud2` ↔ point and color arrays (implemented in srf-engine, `srf_engine/cloud_io.hpp`) | [`srf_point_cloud_reconstruction/cloud_io.hpp`](include/srf_point_cloud_reconstruction/cloud_io.hpp) |

## Flow

```mermaid
flowchart LR
    CAM["depth camera"] -- "points" --> N["point_cloud_<br/>reconstruction"]
    CAM -- "color and<br/>depth images" --> G["gaussian_<br/>splatting"]
    N -- "points<br/>(no robot)" --> S["SLAM"]
    N -- "points" --> E["esdf"]
    S -- "map_path" --> N
    N -- "map_surface,<br/>mesh, objects" --> V["viewers"]
    E -- "distances" --> P["arm planner"]
    G -- ".ply, picture" --> V
```

Parts, threads, rebuilding after a loop, and the states: [architecture](docs/architecture.md). Measured speed, memory and accuracy: [Measured](#measured).

## Node: `PointCloudReconstructionNode` (`point_cloud_reconstruction`)

| | Topic (default) | Type | |
|---|---|---|---|
| in | `camera/depth/color/points` | `sensor_msgs/PointCloud2` | x · y · z float32, optional rgb (RealSense / ROS layout); one cloud per `integrate_period` |
| in | TF `map` → cloud frame | | camera pose at the cloud's stamp; clouds without it are skipped |
| in | `map` | `nav_msgs/OccupancyGrid` (latched, optional) | objects on occupied cells (walls, known obstacles, grown by 5 cm) are skipped — only what the map does not have is an object |
| in | `robot_description` | URDF (latched, optional) | the robot's own body is removed from every cloud (below) |
| in | `map_surface_loaded` | `sensor_msgs/PointCloud2` (latched) | 3D surface of a loaded map; an empty cloud = unload |
| in | `slam_status_topic` (default `""` = off) | `std_msgs/String` (latched) | SLAM state; every change empties the map |
| in | `clear_cloud_topic` (default `""` = off) | `sensor_msgs/PointCloud2` | 360° 3D lidar (x forward · y left · z up): clearing only |
| in | `map_path` | `nav_msgs/Path` (latched) | corrected poses after a loop: the map is rebuilt (see "Loop closures") |
| out | `point_cloud_reconstruction/objects` | `srf_msgs/MapMarkers` | one marker per object on the floor |
| out | `map_surface` | `sensor_msgs/PointCloud2` | TSDF surface in `map`, one point per surface voxel (mean position and color of the points that fell in it; points with rgb 0 have no color: they only build the shape, and a voxel that never got a color is gray 160) |
| out | `points` | `sensor_msgs/PointCloud2` | this frame with the robot's own body removed (sensor frame, the frame's stamp); the input of pose estimation ([srf-cartographer](https://github.com/dooboostore-robotics/srf-cartographer)) |
| out | `point_cloud_reconstruction/floor` | `srf_msgs/MapMarkers` | one marker per measured floor cell (20 cm): `kind` `"floor"`, cell center and floor height |
| out | `point_cloud_reconstruction/mesh` | `nvblox_msgs/Mesh` | colored surface in blocks of 8 voxels, only the blocks that changed (`clear` = drop what you have: the first message after nobody subscribed, and after a reset). Built only while someone subscribes. Color alpha 1 = seen, 0.5 = filled by `fill_holes`. `seq` grows by 1 per message. Subscribe with `QOS_KEEP_ALL`, then call `<node>/get_mesh` (`std_msgs/Empty` → the whole `nvblox_msgs/Mesh` so far, to the caller only) and apply only messages with a higher `seq` than its answer; after a gap in `seq` call it again |
| out | `diagnostics` | `diagnostic_msgs/DiagnosticArray` | once a second: clouds lost to overload and device trouble (below, after "Mesh") |

Each object marker: `name` `object_<n>` (unique within one message), `kind` `"object"`, `frame_id` `map`, `owner` the node name, `properties` `points` (surface voxels), `persistent` false. `pose.position` is the box center (z at mid height) and the axes are ordered by length — **local x = long axis** (the longest of length / width / height: a standing can's long axis is vertical), local y = middle axis, **local z = short axis**. `scale` holds the lengths in the same order (x ≥ y ≥ z, meters), so the long axis direction is `rotate(pose.orientation, (1, 0, 0))` and its length `scale.x`. The whole set is published again after every integrated cloud.

**Self filter.** Like ROS `robot_body_filter`: every URDF link's collision shapes (box, cylinder, sphere; a mesh becomes its STL bounding box) are placed at that link's TF at the cloud's stamp, and points inside them (+ `self_filter_padding`) are dropped before integration — the base, the arm and the gripper fingers, wherever they are. Nothing to configure per link: the URDF lists the links and `robot_state_publisher` ([srf-tf](https://github.com/dooboostore-robotics/srf-tf)) publishes their TF. `package://<package>/<path>` meshes are found as `packages[<package>]/<path>` from the App's table (`Context::Options::packages`, `context.packages()`); meshes that cannot be read are skipped with a warning.

**Parameters** (defaults; start values through the constructor's `parameters` or `Context::Options::parameters`, at run time through the parameter service):

| Parameter | Default | |
|---|---|---|
| `cloud_topic` · `map_topic` · `description_topic` | `camera/depth/color/points` · `map` · `robot_description` | inputs (read-only) |
| `floor_topic` · `loaded_surface_topic` · `slam_status_topic` · `clear_cloud_topic` · `map_path_topic` | `point_cloud_reconstruction/floor` · `map_surface_loaded` · `""` · `""` · `map_path` | `""` = not subscribed (read-only) |
| `objects_topic` · `surface_topic` · `points_topic` · `mesh_topic` | `point_cloud_reconstruction/objects` · `map_surface` · `points` · `point_cloud_reconstruction/mesh` | outputs (read-only) |
| `enable_objects` · `enable_floor` · `enable_mesh` | `true` | switch the topic off and on while running. With both `enable_objects` and `enable_floor` off, objects are not searched at all |
| `map_frame` | `map` | frame of the TSDF, the surface and the markers (read-only) |
| `self_filter_padding` | 0.02 m | body shapes are grown by this (0 = self filter off) |
| `device` | `auto` | TSDF device: `auto` (cuda → gpu → mps → cpu) · `cuda` · `gpu` · `mps` · `cpu`; falls back to the next one |
| `voxel_size` | 0.01 m | |
| `truncation` | 0.04 m | distances are kept this far in front of / behind a surface |
| `max_weight` | 20 | weight cap (smaller = follows a changed world sooner) |
| `decay_half_life` | 0 s | time for weights to halve (0 = off) |
| `depth_noise` | 0.005 m | depth σ at 1 m, grows with range² (larger = erases less) |
| `min_weight` | 0.2 | voxels with less weight than this are neither surface nor mesh |
| `min_view_angle_deg` | 10° | measurements lying along their viewing ray more steeply than this are dropped before integration: points smeared between a near edge and what is behind it (same test as laser_filters `ScanShadowsFilter`; 0 = keep all) |
| `weight_by_range` | `true` | weight of a measurement: `false` = always 1; `true` = 1 / range² (1 within 1 m) × cos of the viewing angle, so what was seen near and head-on wins. Far surfaces then need a lower `min_weight` |
| `max_range_m` | 3.0 m | points farther from the camera do not create surface |
| `clear_range_m` | 0 m | farther points up to this distance only clear the voxels in front of them (≤ `max_range_m` = off) |
| `occluded_clear_m` | 0 m | when > 0: in a direction seen again, old voxels more than `truncation` (+ noise) behind all 3×3 neighbouring measurements, within this distance, are erased. The real back face of a thin object is erased too while seen from the front (0 = off) |
| `clear_miss_range_m` | 0 m | for `clear_cloud_topic`: directions where the lidar hit nothing are cleared up to this distance (0 = off) |
| `clear_miss_min_deg` · `clear_miss_max_deg` · `clear_miss_ring_deg` | -15 · 15 · 2 | vertical range and ring spacing of that lidar |
| `floor_fit` | `false` | per frame, fit the floor plane and correct the pose so it is level at map z = 0 (tilt ≤ 6°, shift ≤ 12 cm). Without a visible floor the last correction is reused for up to 1 s |
| `integrate_period` | 0.2 s | interval between integrated clouds |
| `mesh_period` | 1.0 s | shortest interval between two meshes (skipped while the last one is still being made) |
| `enable_reintegration` | `true` | keep the integrated clouds and rebuild the whole map with the corrected poses when SLAM closes a loop (`map_path_topic`); see "Loop closures" |
| `reintegration_memory_mb` | 500 MB | limit for the kept clouds. Above it, the frames that moved least are dropped first (spacing 2 cm · 1°, then doubled), so everything walked past stays |
| `base_frame` | `base_footprint` | the frame whose poses `map_path_topic` carries (the `tracking_frame` of srf-cartographer) |
| `odom_frame` · `odom_timeout` | `odom` · 0.1 s | before a cloud goes out on `points`, wait up to this long for its `odom` pose; sent earlier, SLAM would draw it with the pose before. Without one it goes out all the same (0 = do not wait, at most 1 s) |
| `mesher` | `surface_nets` | how the mesh is built: `surface_nets` (one vertex per voxel cube, smooth, fewer triangles) or `marching_cubes` (a vertex on every crossing edge, follows edges exactly) — `SurfaceMesher` subclasses in `surface_mesher.hpp` |
| `fill_holes` | `none` | holes in the mesh (`mesh_topic` and mesh listener), as text (quote it in yaml): `"none"` = only what was seen; `"0.15"` = fill holes up to 15 cm in **diameter** (Open3D's `hole_size` is a radius); `"full"` = everything hidden inside the room is covered: the boundary of the space the camera saw to be empty (Curless & Levoy 1996), so passages and doorways stay open; columns never seen are covered at the height of the floor and desks around them. A ceiling that was not seen and the outside of the walls get no faces, so the room stays visible from above. It takes seconds for a whole room (about 5 s for 11 × 17 m at 3 cm on a busy PC), and is made anew each time. Display only: the surface topic, objects and floor never contain filled area. `stats()` has the filled triangles and area, `TsdfMesh::filled` tells which triangles. Applies from the next mesh, the map stays |
| `fill_holes_initial` | | read-only: `fill_holes` when the node started (viewers show it as the config file's value) |
| `smooth` | 10 | Taubin smoothing passes on the surface (0 = raw voxels). Floor height and tilt, object box heights, the surface topic and the mesh all come from the smoothed surface |
| `smooth_lambda` | 0.5 | how far each point moves toward its neighbors' mean per pass (0 ~ 1) |
| `smooth_mu` | -0.53 | the push back after each pull (-1 ~ 0); keep \|μ\| slightly above λ so the surface does not shrink |

**Why these three defaults** (2026-12-23, one lap of a simulated 11 × 17 m classroom with D435 noise fitted to a real unit, true poses, 3 cm voxels, two rooms not used for tuning): mesh within 2 cm of the true surface 63 → 97 %, mesh F-score at 2 cm 65 → 80 and at 5 cm 80 → 89. With `occluded_clear_m` 1.5 → 0 as well it is 88 and 95: clearing behind what is seen again also clears real surfaces. Keep it 0, also where things move. A removed object is gone at 0 too once the camera sees through its place, but if a moved object covers the old place, the old surface stays inside it. Close up at 1 cm (four objects, four runs): all are still found with the same 6 mm size error, and false objects drop from 260 to 189.

Topic parameters and `map_frame` are read-only (ROS 2 `read_only`): `<node>/set_parameters` rejects them, they are fixed when the node starts. Every other parameter takes effect as soon as it is set.

**Mesh.** Built with the `mesher` method and smoothed, on its own thread and at most once a second, from a copy of the voxels: integrating and publishing the surface go on meanwhile. Only the blocks that changed and those around them are redone (the surface points too), so at 3 cm voxels the mesh is about 1 s behind the camera ([Measured](#measured)). At 1.5 cm it does not keep up in an 11 × 17 m room (measured 2026-12-23): 0.2–2 s for the first minute, then about 10 s; `fill_holes: "full"` and the mesh listener always get a whole pass. Other processes take `mesh_topic`; in the same process `set_mesh_listener(MeshListener)` gets the whole `TsdfMesh` (vertex positions, normals, camera colors, triangles) every time. Nothing is meshed while nobody listens or subscribes; `set_mesh_listener(nullptr)` removes it.

Changing a TSDF value (`device`, `voxel_size`, `truncation`, `max_weight`, `decay_half_life`, `depth_noise`, `min_weight`, `min_view_angle_deg`, `weight_by_range`, `max_range_m`, `clear_range_m`, `occluded_clear_m`) rebuilds the map from scratch. `points` and the TSDF each run on the node's own thread, so the executor is never blocked and `points` keeps coming at `integrate_period` while the TSDF is busy. Integrating a cloud takes a few ms, but the surface (extraction, smoothing, objects) about 1 s once a room is mapped: while clouds are waiting, or the last surface took longer than `integrate_period`, the node only integrates them and publishes the surface every 2 × the time the last one took, at least 1 s apart (cloud time), so surfaces take at most half of the time. When clouds stop for 1 s, the surface is published once more with everything integrated. Up to 25 clouds wait; beyond that the oldest is dropped. The clouds lost this way are in `stats()` and, once a second, on `diagnostics` (`points_skipped`, `tsdf_skipped`). When the GPU fails, the second status there, `<node>: 3D 지도`, is at WARN with the reason: the map went on on the cpu, is being rebuilt from the kept clouds, or was lost (`enable_reintegration` off). The first status also has `device`, `blocks`, `surface`, `integrate_ms`, `surface_ms`, `history_shots`, `history_mb`, `reintegrating`, `reintegrations`, `reintegration_s`, `mesh_busy`, `mesh_stamp` (cloud time of the last mesh), `mesh_ms`, `mesh_triangles` and `mesh_filled_triangles`. `wait_points(seconds)` waits until every received cloud is out on `points` — replays call it before the next cloud. `stats()` returns the device in use (e.g. `"mps: Apple M1 Max"`), TSDF blocks, surface voxels, objects, integrated clouds, body shapes, the body points dropped from the last cloud, mesh triangles, floor cells with the highest and lowest floor height, and the last `floor_fit` correction (height change, tilt, frames without one).

```cpp
#include "srf_engine/app.hpp"
#include "srf_engine/app_config.hpp"
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"

int main() {
  srf_engine::Context::Options options;
  options.packages = srf_engine::AppConfig::load("configs/app.yaml").packages();  // for package:// meshes
  srf_engine::App app([](srf_engine::Context& context) {
    std::vector<std::unique_ptr<srf_engine::Node>> nodes;
    nodes.push_back(std::make_unique<srf_point_cloud_reconstruction::PointCloudReconstructionNode>(
        context, "point_cloud_reconstruction"));
    return nodes;
  }, options);
  std::this_thread::sleep_for(std::chrono::hours(1));
}
```

## Node: `EsdfNode` (`esdf`)

Gives an arm planner the distance to the nearest object for every cell of a box. It builds its own TSDF in `odom`, apart from the map on screen: it does not jump when a loop closes, and only cells measured several times count as objects.

| | Name | Type | |
|---|---|---|---|
| in | `points` | `sensor_msgs/PointCloud2` | cloud without the robot's own body, or the camera's own cloud with `self_filter_padding` |
| in | `robot_description` | URDF (latched) | the body to remove; needed only with `self_filter_padding` |
| in | TF `odom` → cloud frame | | a jump of more than 1 m within 1 s empties the map |
| service | `<node>/get_esdf_and_gradient` | `nvblox_msgs/srv/EsdfAndGradients` | `use_aabb` must be on and `frame_id` must be `global_frame`; up to 400 cells per axis. The answer is in m, in x, y, z order (z changes fastest). Otherwise `success` is false. In-process only |

| Parameter | Default | |
|---|---|---|
| `enable_esdf` | `true` | off: nothing is integrated, the map is dropped and the service answers `success` false. On again starts from an empty map |
| `self_filter_padding` | 0 m | points inside the robot's body (grown by this) are dropped, as in `point_cloud_reconstruction`; until `robot_description` has come no cloud is used. 0 = off, the cloud must come without the body |
| `map_clearing_radius_m` | 5.0 m | once a second, cells farther than this from the camera are forgotten (name and default of nvblox); 0 or less = never |
| `integrate_period` | 0.2 s | interval between integrated clouds |
| `min_weight` | 2.0 | weight from which a cell counts as an object |
| `esdf_and_gradients_unobserved_value` | -1000 | value of cells never seen |
| `smallest_piece` | 0 | pieces with fewer cells than this that float in seen free space are not objects; 0 = every piece is one |
| `global_frame` · `cloud_topic` · `device` | `odom` · `points` · `auto` | read-only |
| `voxel_size` · `max_range_m` · `clear_range_m` | 0.01 m · 3.0 m · 8.0 m | read-only |

## Node: `GaussianSplattingNode` (`gaussian_splatting`)

Learns Gaussian splats, a photo-like appearance, from the color photos taken while walking. The measured shape stays with the surface and mesh of `point_cloud_reconstruction`. It runs only when an App creates it, on its own thread.

| | Topic (default) | Type | |
|---|---|---|---|
| in | `camera/color/image_raw` · `camera/depth/image_rect_raw` | `sensor_msgs/Image` | color `rgb8` or `bgr8` (not jpeg), depth `16UC1` |
| in | the `camera_info` next to each | `sensor_msgs/CameraInfo` | intrinsics; distortion is taken as none |
| in | TF `map` → `odom` → color and depth frames | | pose at the moment of the photo. Color to depth is TF as well: with values from a drawing it is off by a few px |
| in | `map_path` | `nav_msgs/Path` (latched) | corrected poses after a loop: photos and splats are moved and learning goes on |
| in | `slam_status_topic` (default `""` = off) | `std_msgs/String` (latched) | SLAM state; every change empties the splats, and no photos are taken while it is `idle` |
| out | `gaussian_splatting/image` | `sensor_msgs/Image` | the splats seen from the last photo's pose; drawn only while someone subscribes |

Services: `<node>/save` (`std_msgs/String` = path of the `.ply` → `std_msgs/Bool`), `<node>/reset` (`std_srvs/Trigger`). Saving does not wait for the training to end: it writes what was learned so far. A picture that does not fit (size, bytes, encoding) is dropped (`photos_bad`). If the computation fails (the GPU is full), learning stops until `reset`, all its GPU memory is given back to SLAM and the 3D map, and `diagnostics` is at ERROR with the reason. What was learned stays in host memory and can still be saved (slower: 28 s for 300 photos and 500000 splats). Progress (`steps`, `steps_total`, `remaining_s`), photos, splats and loss are on `diagnostics` and in `stats()`.

| Parameter | Default | |
|---|---|---|
| `enable_training` | `true` | off = no photos are taken and nothing is computed; on again goes on from there |
| `enable_image` | `true` | the picture topic |
| `gpu_share` | 0.3 | share of the time used while photos arrive. OpenCL has no priorities, so the node rests after every step and leaves the GPU to SLAM. Once no photo came for `idle_after` (2 s) it does not rest |
| `photo_period` · `photo_distance` · `photo_angle_deg` | 0.2 s · 0.05 m · 3° | spacing of photos: the time must pass, and either the distance or the angle |
| `max_blur_px` · `exposure` | 5 px · 0.03 s | photos that smear more than this during the exposure, 2 m away, are dropped (speed from TF) |
| `idle_after` · `image_period` | 2 s · 1 s | without a photo for this long it trains without resting · interval between pictures |
| `max_photos` | 300 | 1–1000; a 848 × 480 photo takes 2.5 MB on the device. When full, every new photo drops the older of the two closest ones and learning goes on (`photos_thinned`) |
| `fill_holes` | `"full"` | holes in the saved `.ply`. Same values as `fill_holes` of `point_cloud_reconstruction` (`"none"`, a diameter in m, `"full"`). Changed while running, it counts from the next save |
| `fill_holes_initial` | | read-only: `fill_holes` when the node started |
| `steps` · `max_splats` · `sh_degree` · `device` | 20000 · 500000 · 1 · `auto` | read-only. `steps` is the most it learns: each photo opens 200 steps, so standing still does not use them up. Once `steps` are used, later photos are not learned (warning on `diagnostics`). `auto` = cuda → gpu → mps; without a GPU the node stops and says why. The cpu is used only with `cpu` |
| `color_topic` · `depth_topic` · `map_path_topic` · `slam_status_topic` · `image_topic` · `map_frame` · `odom_frame` · `base_frame` | | read-only |

**Filling on save.** `save` takes the map's surface (`surface.ply`) in the folder it saves to and adds opaque splats where the learned ones cover it too little, except where a learned photo looked through (in front of the measured depth). So save the map first. With `"full"` and a map whose surface was not filled, it is rebuilt from `keyframe_clouds.bin`; without that file only the faces that are there are used. With no surface at all only the learned splats are saved. The number added, or the reason for none, is in the log and in `saved_filled` on `diagnostics`. What is being learned does not change.

**Measured.** See [Measured](#measured). Where the nearest learned photo is more than 0.3 m away it falls to about 24 dB. Filling costs the held-out photos 0.04–0.26 dB (whole picture, measured 2026-12-23).

**GPU memory** (NVIDIA, 848 × 480 photos, `sh_degree` 1; MiB of the process, context included): 105 photos and 500000 splats 800, 300 and 500000 (the default limits) 1380; about 3 per photo and 0.08 per 100 splats. The TSDF takes 18 KiB per block, in buffers that double: 2100 blocks 180, 8300 400, 30000 680 (one walk through a maze at 3 cm: 4400 blocks), and twice the blocks while it is rebuilt after a loop. If they do not all fit, lower `max_photos` first.

## Measured

On a laptop with an RTX 5060. **Not measured yet on a robot (Raspberry Pi).** Hand-held D435 recordings; one run each unless noted, 2026-12-24.

TSDF and mesh on the GPU. Built from every second cloud and scored against the others, so pose errors count too:

| Walk | Voxel | Integrate one cloud (95 %) | Whole mesh | Floor within 4 cm | Walls within 4 cm | GPU memory of the process |
|---|---|---|---|---|---|---|
| maze, 62 s | 3 cm | 4.5 (6.0) ms | 167 ms | 95 % | 70 % | 246 MB |
| maze, 62 s | 2 cm | 6.8 (9.7) ms | 606 ms | 97 % | 73 % | 390 MB |
| maze, 108 s | 3 cm | 4.7 (6.2) ms | 547 ms | 92 % | 61 % | 390 MB |
| maze, 108 s | 2 cm | 6.4 (9.3) ms | 1434 ms | 94 % | 64 % | 678 MB |
| room, 131 s | 3 cm | 5.4 (9.8) ms | 574 ms | 94 % | 62 % | 390 MB |
| room, 131 s | 2 cm | 6.2 (9.7) ms | 1700 ms | 95 % | 65 % | 678 MB |

The whole node (62 s maze, at the speed of the recording, 3 cm voxels):

| What | Value |
|---|---|
| Clouds not integrated · not published on `points` | 0 · 0 / 303 |
| Mesh behind the camera: median · 95 % · longest | 0.8 · 1.2 · 1.4 s |
| Mesh topic | 1.8 MB/s |
| Rebuild after a loop, 301 clouds (38 MB kept) | 6.3 s; 15.7 s while splats are trained too |

Gaussian splats: 62 s maze, 848 × 480 photos, 45 held-out photos in 1.5 s blocks (three blocks), brightness matched per photo, on the pixels a 1 cm mesh covers, 2026-12-23. **The poses had been refined afterwards by matching the photos**: with the SLAM poses the node gets, the one block compared was 0.6 dB lower (7000 steps, 27.9 → 27.3).

| | PSNR | SSIM | Depth off by | Training time |
|---|---|---|---|---|
| Splats, 20000 steps | 29.5 dB | 0.90 | 18 mm | 12–19 min |
| Splats, 7000 steps | 28.9 dB | 0.90 | 18 mm | 3–4 min |
| 1 cm mesh of the same photos, drawn | 22.7 dB | 0.79 | 20 mm | – |

## Loaded maps, SLAM state and lidar clearing

- **Loaded 3D map** (`loaded_surface_topic`): on arrival the current map is emptied and this surface becomes the base. `map_surface` carries the newly built surface plus the loaded points in voxels it does not cover; loaded points have 1 in the top byte of `rgb`. Floor, objects and mesh come from the newly built surface only.
- **SLAM state** (`slam_status_topic`): every change of value empties the map. While it is `idle`, nothing is integrated and the loaded surface is not published either.
- **Loop closures** (`map_path_topic`, `nav_msgs/Path`): when SLAM corrects the poses it passed through, everything built before with the old poses is off (double walls). The node keeps each integrated cloud reduced to one point per viewing direction (6 bytes per measurement, about 120 KB per D435 frame) with its odom poses. When a path arrives and any frame moved by more than 1 cm or 0.3°, it builds a second map from the start with the corrected poses, in between the new clouds, and swaps it in when done; until then the old map stays on screen. A loop that closes meanwhile is handled after that. Frames between keyframes follow the two around them. Not kept: `clear_cloud_topic` clouds (what only the lidar cleared can come back). `reset`, a new map and a loaded map empty the store.
- **Reset**: service `<node>/reset` (`std_srvs/Trigger`) empties the map.
- **Lidar clearing** (`clear_cloud_topic`): the cloud is split into the six faces of a cube and only voxels the rays passed through are updated. No voxels or surface are created, and it acts only once the camera has built a map. One cloud per `integrate_period`. Black or transparent surfaces can look like "nothing hit".

## Pieces you can use without the node

All pure computation (no node, no threads):

- **`TsdfMap`** (`tsdf_map.hpp`): block-sparse TSDF (8×8×8 voxel blocks around surfaces only, block list in a hash, voxel values on the device) with projective, noise-aware updates as in KinectFusion / voxblox / nvblox. Moved objects disappear once the camera sees through where they were; occluded voxels and directions with no measurement (holes, the gripper, outside the view) are left as they are; surfaces seen far and shallow stay. `integrate(points, colors, map_from_camera, stamp)` takes points in the camera optical frame; `surface(min_weight)` returns the surface voxels; `backend_name()` tells which device it ended up on. When the GPU fails (out of memory), the map is read back and goes on on the cpu, and `fault()` says why; if the device cannot even be read, `lost()` is true and the map starts over — the reconstruction node then rebuilds it from the clouds it kept. `mesh(mesher)` builds the surface mesh with a `SurfaceMesher` (default surface nets).
- **`SplatTrainer`** (`splat_map.hpp`): Gaussian splats (the equations of 3D Gaussian Splatting, Kerbl 2023). `add(photo)` takes a photo (rgb8, intrinsics, camera pose, depth aligned to the color pixels) and places first splats from its depth where nothing is covered yet; every `step()` learns from one photo. A brightness gain per photo is learned too (auto exposure). Each photo opens 200 steps, up to `steps` (`steps_total()`), and `thin()` drops the older of the two closest photos. `move(poses)` moves the photos, and the splats each one placed, to the poses SLAM corrected. `picture(camera, pose)` draws color, depth and coverage from anywhere, `splats()` returns the result, `filled(mesh)` the result with the surface added where it covers too little (`filling_splats`). First splats can also be given: `initial_splats(surface)` makes a round one per colored point, `initial_splats(mesh)` a flat one per mesh vertex. `write_splats` / `read_splats` use the standard 3DGS `.ply` and give every value back unchanged. `align_depth` moves depth to the color pixels.
- **`find_object_boxes`** (`object_boxes.hpp`): boxes of the clusters standing on the floor. The floor height is measured locally from the rebuilt floor (per `floor_cell`), not taken as z = 0; clusters larger than `max_size` (walls) or with fewer than `min_points` (noise) are dropped, and a `MapMask` skips what the 2D map already has. `box_pose` turns a box into the marker pose + scale above.
- **`body_shapes` / `inside`** (`robot_body.hpp`): a URDF's collision shapes per link, and a point-in-shape test with padding.
- **`read_cloud` / `make_cloud`** (`cloud_io.hpp`): `PointCloud2` ↔ point and color arrays (rgb optional; gray when missing).

## Build

Put srf-engine and srf-tf next to this repo (or pass `-DSRF_ENGINE_DIR=` / `-DSRF_TF_DIR=`; without either they are fetched from GitHub once). OpenCL is optional: without it the TSDF runs on the cpu only (CMake prints which). The GPU device is picked by srf-engine (`srf_engine/compute/opencl_device.hpp`, `SRF_ENGINE_HAS_OPENCL`).

```bash
git clone https://github.com/dooboostore-robotics/srf-engine.git
git clone https://github.com/dooboostore-robotics/srf-tf.git
git clone https://github.com/dooboostore-robotics/srf-point-cloud-reconstruction.git && cd srf-point-cloud-reconstruction
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j 4
ctest --test-dir build --output-on-failure      # srf_point_cloud_reconstruction_tests
```

The cpu / GPU parity test (`tsdf_map_gpu_matches_cpu`) is built only with OpenCL and skips itself on machines without a GPU.

In your project, after srf-engine and srf-tf:

```cmake
add_subdirectory(../srf-point-cloud-reconstruction srf_point_cloud_reconstruction)
target_link_libraries(my_robot PRIVATE srf_point_cloud_reconstruction::srf_point_cloud_reconstruction)
```

## License

MIT — see [LICENSE](LICENSE).
