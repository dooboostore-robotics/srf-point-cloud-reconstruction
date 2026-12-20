English · [한국어](README_KO.md)

# srf-point-cloud-reconstruction — 3D reconstruction from point clouds

> **Summary**: 3D reconstruction for srf robots, in the spirit of nvblox. The **point_cloud_reconstruction** node builds a **TSDF** map from a camera's point cloud and TF (on the cpu, or on the GPU through OpenCL), removes the robot's own body from every cloud using its URDF, and publishes the rebuilt surface and the **objects on the floor as 3D markers** (`MapMarkers`). It draws nothing and knows nothing about viewers or simulators — the application that uses it does the drawing; it builds a mesh only for an in-process listener (`set_mesh_listener`).

![object-detector (srf-examples recycling-ws) drawing what this library publishes: the TSDF surface rebuilt from the robot's point cloud, the robot model, lidar dots and 3D boxes around objects on the floor](docs/images/object-detector-tsdf-objects.png)

*The object-detector app of [srf-examples](https://github.com/dooboostore-robotics/srf-examples) (recycling-ws) on top of this library. Gray voxels are the TSDF surface (`map_surface`) rebuilt from the robot's RealSense cloud, yellow boxes are the objects on the floor (`point_cloud_reconstruction/objects`), red dots are the lidar against the map. The status bar shows the node's `stats()`: TSDF on `mps: Apple M1 Max`, blocks, surface voxels, objects and integrated clouds.*

Part of the [srf family](https://github.com/dooboostore-robotics/srf#the-srf-family): one static library, `srf_point_cloud_reconstruction` (CMake target `srf_point_cloud_reconstruction::srf_point_cloud_reconstruction`), built on [srf-engine](https://github.com/dooboostore-robotics/srf-engine) and [srf-tf](https://github.com/dooboostore-robotics/srf-tf). Fills the place of nvblox (TSDF + obstacles from depth) for srf.

| Part | Header |
|---|---|
| point_cloud_reconstruction node: `PointCloudReconstructionNode` | [`srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp`](include/srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp) |
| `TsdfMap`, `TsdfOptions`, `TsdfSurface` — block-sparse TSDF, cpu or OpenCL | [`srf_point_cloud_reconstruction/tsdf_map.hpp`](include/srf_point_cloud_reconstruction/tsdf_map.hpp) |
| `find_object_boxes`, `ObjectBox`, `ObjectBoxOptions`, `MapMask`, `box_pose` — objects on the floor | [`srf_point_cloud_reconstruction/object_boxes.hpp`](include/srf_point_cloud_reconstruction/object_boxes.hpp) |
| `body_shapes`, `inside`, `BodyShape` — the robot's collision shapes from its URDF (implemented in srf-tf, `srf_tf/robot_body.hpp`) | [`srf_point_cloud_reconstruction/robot_body.hpp`](include/srf_point_cloud_reconstruction/robot_body.hpp) |
| `read_cloud` / `make_cloud` — `PointCloud2` ↔ point and color arrays (implemented in srf-engine, `srf_engine/cloud_io.hpp`) | [`srf_point_cloud_reconstruction/cloud_io.hpp`](include/srf_point_cloud_reconstruction/cloud_io.hpp) |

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
| out | `point_cloud_reconstruction/objects` | `srf_msgs/MapMarkers` | one marker per object on the floor |
| out | `map_surface` | `sensor_msgs/PointCloud2` | TSDF surface in `map`, one point per surface voxel (mean position and color of the points that fell in it) |
| out | `points` | `sensor_msgs/PointCloud2` | this frame with the robot's own body removed (sensor frame, the frame's stamp); the input of pose estimation ([srf-cartographer](https://github.com/dooboostore-robotics/srf-cartographer)) |
| out | `point_cloud_reconstruction/floor` | `srf_msgs/MapMarkers` | one marker per measured floor cell (20 cm): `kind` `"floor"`, cell center and floor height |

Each object marker: `name` `object_<n>` (unique within one message), `kind` `"object"`, `frame_id` `map`, `owner` the node name, `properties` `points` (surface voxels), `persistent` false. `pose.position` is the box center (z at mid height) and the axes are ordered by length — **local x = long axis** (the longest of length / width / height: a standing can's long axis is vertical), local y = middle axis, **local z = short axis**. `scale` holds the lengths in the same order (x ≥ y ≥ z, meters), so the long axis direction is `rotate(pose.orientation, (1, 0, 0))` and its length `scale.x`. The whole set is published again after every integrated cloud.

**Self filter.** Like ROS `robot_body_filter`: every URDF link's collision shapes (box, cylinder, sphere; a mesh becomes its STL bounding box) are placed at that link's TF at the cloud's stamp, and points inside them (+ `self_filter_padding`) are dropped before integration — the base, the arm and the gripper fingers, wherever they are. Nothing to configure per link: the URDF lists the links and `robot_state_publisher` ([srf-tf](https://github.com/dooboostore-robotics/srf-tf)) publishes their TF. `package://<package>/<path>` meshes are found as `<package_path>/<package>/<path>`; meshes that cannot be read are skipped with a warning.

**Parameters** (defaults; start values through the constructor's `parameters` or `Context::Options::parameters`, at run time through the parameter service):

| Parameter | Default | |
|---|---|---|
| `cloud_topic` · `map_topic` · `description_topic` | `camera/depth/color/points` · `map` · `robot_description` | inputs (read-only) |
| `floor_topic` · `loaded_surface_topic` · `slam_status_topic` · `clear_cloud_topic` | `point_cloud_reconstruction/floor` · `map_surface_loaded` · `""` · `""` | `""` = not subscribed (read-only) |
| `objects_topic` · `surface_topic` · `points_topic` | `point_cloud_reconstruction/objects` · `map_surface` · `points` | outputs (read-only) |
| `map_frame` | `map` | frame of the TSDF, the surface and the markers (read-only) |
| `package_path` | `""` | folder where `package://` meshes are found (read-only) |
| `self_filter_padding` | 0.02 m | body shapes are grown by this (0 = self filter off) |
| `device` | `auto` | TSDF device: `auto` (cuda → gpu → mps → cpu) · `cuda` · `gpu` · `mps` · `cpu`; falls back to the next one |
| `voxel_size` | 0.01 m | |
| `truncation` | 0.04 m | distances are kept this far in front of / behind a surface |
| `max_weight` | 20 | weight cap (smaller = follows a changed world sooner) |
| `decay_half_life` | 0 s | time for weights to halve (0 = off) |
| `depth_noise` | 0.005 m | depth σ at 1 m, grows with range² (larger = erases less) |
| `max_range_m` | 3.0 m | points farther from the camera do not create surface |
| `clear_range_m` | 0 m | farther points up to this distance only clear the voxels in front of them (≤ `max_range_m` = off) |
| `occluded_clear_m` | 0 m | when > 0: in a direction seen again, old voxels more than `truncation` (+ noise) behind all 3×3 neighbouring measurements, within this distance, are erased. The real back face of a thin object is erased too while seen from the front (0 = off) |
| `clear_miss_range_m` | 0 m | for `clear_cloud_topic`: directions where the lidar hit nothing are cleared up to this distance (0 = off) |
| `clear_miss_min_deg` · `clear_miss_max_deg` · `clear_miss_ring_deg` | -15 · 15 · 2 | vertical range and ring spacing of that lidar |
| `floor_fit` | `false` | per frame, fit the floor plane and correct the pose so it is level at map z = 0 (tilt ≤ 6°, shift ≤ 12 cm). Without a visible floor the last correction is reused for up to 1 s |
| `integrate_period` | 0.2 s | interval between integrated clouds |
| `mesher` | `surface_nets` | how the mesh for the mesh listener is built: `surface_nets` (one vertex per voxel cube, smooth, fewer triangles) or `marching_cubes` (a vertex on every crossing edge, follows edges exactly) — `SurfaceMesher` subclasses in `surface_mesher.hpp` |
| `smooth` | 10 | Taubin smoothing passes on the surface (0 = raw voxels). Floor height and tilt, object box heights, the surface topic and the mesh all come from the smoothed surface |
| `smooth_lambda` | 0.5 | how far each point moves toward its neighbors' mean per pass (0 ~ 1) |
| `smooth_mu` | -0.53 | the push back after each pull (-1 ~ 0); keep \|μ\| slightly above λ so the surface does not shrink |

Topic, frame and path parameters are read-only (ROS 2 `read_only`): `<node>/set_parameters` rejects them, they are fixed when the node starts. Every other parameter takes effect as soon as it is set.

**Mesh listener.** `set_mesh_listener(MeshListener)` takes an in-process callback, not a topic (there is no mesh message type yet). It gets the TSDF surface mesh (vertex positions, normals, camera colors, triangles: `TsdfMesh`) after every integrated cloud, built with the `mesher` method on the smoothed surface. Nothing is meshed while no listener is set; `set_mesh_listener(nullptr)` removes it.

Changing a TSDF value (`device`, `voxel_size`, `truncation`, `max_weight`, `decay_half_life`, `depth_noise`, `max_range_m`, `clear_range_m`, `occluded_clear_m`) rebuilds the map from scratch. Integration runs on the node's own worker thread, so the executor is never blocked; when it falls behind, the newest cloud wins. `stats()` returns the device in use (e.g. `"mps: Apple M1 Max"`), TSDF blocks, surface voxels, objects, integrated clouds, body shapes, the body points dropped from the last cloud, mesh triangles, floor cells with the highest and lowest floor height, and the last `floor_fit` correction (height change, tilt, frames without one).

```cpp
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"

srf_engine::App app([](srf_engine::Context& context) {
  std::vector<std::unique_ptr<srf_engine::Node>> nodes;
  nodes.push_back(std::make_unique<srf_point_cloud_reconstruction::PointCloudReconstructionNode>(
      context, "point_cloud_reconstruction", std::map<std::string, srf_engine::ParamValue>{{"package_path", std::string("/path/to/description")}}));
  return nodes;
}, network);
```

## Loaded maps, SLAM state and lidar clearing

- **Loaded 3D map** (`loaded_surface_topic`): on arrival the current map is emptied and this surface becomes the base. `map_surface` carries the newly built surface plus the loaded points in voxels it does not cover; loaded points have 1 in the top byte of `rgb`. Floor, objects and mesh come from the newly built surface only.
- **SLAM state** (`slam_status_topic`): every change of value empties the map. While it is `idle`, nothing is integrated and the loaded surface is not published either.
- **Lidar clearing** (`clear_cloud_topic`): the cloud is split into the six faces of a cube and only voxels the rays passed through are updated. No voxels or surface are created, and it acts only once the camera has built a map. One cloud per `integrate_period`. Black or transparent surfaces can look like "nothing hit".

## Pieces you can use without the node

All pure computation (no node, no threads):

- **`TsdfMap`** (`tsdf_map.hpp`): block-sparse TSDF (8×8×8 voxel blocks around surfaces only, block list in a hash, voxel values on the device) with projective, noise-aware updates as in KinectFusion / voxblox / nvblox. Moved objects disappear once the camera sees through where they were; occluded voxels and directions with no measurement (holes, the gripper, outside the view) are left as they are; surfaces seen far and shallow stay. `integrate(points, colors, map_from_camera, stamp)` takes points in the camera optical frame; `surface(min_weight)` returns the surface voxels; `backend_name()` tells which device it ended up on. A GPU failure falls back to the cpu and starts over. `mesh(mesher)` builds the surface mesh with a `SurfaceMesher` (default surface nets).
- **`find_object_boxes`** (`object_boxes.hpp`): boxes of the clusters standing on the floor. The floor height is measured locally from the rebuilt floor (per `floor_cell`), not taken as z = 0; clusters larger than `max_size` (walls) or with fewer than `min_points` (noise) are dropped, and a `MapMask` skips what the 2D map already has. `box_pose` turns a box into the marker pose + scale above.
- **`body_shapes` / `inside`** (`robot_body.hpp`): a URDF's collision shapes per link, and a point-in-shape test with padding.
- **`read_cloud` / `make_cloud`** (`cloud_io.hpp`): `PointCloud2` ↔ point and color arrays (rgb optional; gray when missing).

## Build

Put srf-engine and srf-tf next to this repo (or pass `-DSRF_ENGINE_DIR=` / `-DSRF_TF_DIR=`; without either they are fetched from GitHub once). OpenCL is optional: without it the TSDF runs on the cpu only (CMake prints which).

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
