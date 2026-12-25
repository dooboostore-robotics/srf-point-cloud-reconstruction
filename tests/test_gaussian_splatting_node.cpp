// GaussianSplattingNode: photos + depth + TF in → learns, draws, saves; a corrected path moves the photos; off means no work
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>

#include "splat_backend.hpp"
#include "srf_engine/cloud_io.hpp"
#include "srf_engine/context.hpp"
#include "srf_engine/qos.hpp"
#include "srf_point_cloud_reconstruction/nodes/gaussian_splatting_node.hpp"
#include "test_framework.hpp"

namespace {
namespace msgs = srf_engine::msgs;

template <class Done>
bool wait_for(const Done& done, double seconds = 20.0) {
  for (int i = 0; i < static_cast<int>(seconds * 50); ++i) {
    if (done()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return done();
}

msgs::CameraInfo lens(const std::string& frame) {
  msgs::CameraInfo info;
  info.header.frame_id = frame, info.width = 80, info.height = 60;
  info.k = {70, 0, 39.5, 0, 70, 29.5, 0, 0, 1};
  return info;
}

// A striped wall 1.5 m in front of the camera, which is at x
msgs::Image color(double stamp, double x) {
  msgs::Image image;
  image.header = {stamp, "camera_color_optical_frame"}, image.width = 80, image.height = 60, image.encoding = "rgb8", image.step = 240;
  for (int v = 0; v < 60; ++v)
    for (int u = 0; u < 80; ++u) {
      const double at = x + (u - 39.5) / 70 * 1.5;
      for (const double c : {0.5 + 0.4 * std::sin(9 * at), 0.3 + 0.004 * v, 0.6}) image.data.push_back(static_cast<std::uint8_t>(c * 255));
    }
  return image;
}

msgs::Image depth(double stamp) {
  msgs::Image image;
  image.header = {stamp, "camera_depth_optical_frame"}, image.width = 80, image.height = 60, image.encoding = "16UC1", image.step = 160;
  const std::uint16_t mm = 1500;
  image.data.resize(80 * 60 * 2);
  for (std::size_t i = 0; i < image.data.size(); i += 2) std::memcpy(&image.data[i], &mm, 2);
  return image;
}
// The camera of a walk: TF, camera_info and pictures; keeps the last splat status
struct World {
  srf_engine::Node node;
  srf_tf::TransformBroadcaster tf{node};
  srf_tf::StaticTransformBroadcaster fixed{node};
  double stamp = 10.0;
  std::mutex mutex;
  msgs::DiagnosticStatus last;

  explicit World(srf_engine::Context& context) : node(context, "world") {
    fixed.send_transform(msgs::TransformStamped{{0.0, "map"}, "odom", {}});
    fixed.send_transform(msgs::TransformStamped{{0.0, "base_footprint"}, "camera_color_optical_frame", {}});
    fixed.send_transform(msgs::TransformStamped{{0.0, "camera_color_optical_frame"}, "camera_depth_optical_frame", {}});
    node.subscribe<msgs::DiagnosticArray>(srf_engine::DIAGNOSTICS_TOPIC_NAME, [this](const msgs::DiagnosticArray& m) {
      std::lock_guard<std::mutex> lock(mutex);
      for (const auto& s : m.status)
        if (s.name == "gaussian_splatting: splats") last = s;
    });
  }
  void send(double x, const msgs::Image& picture) {
    tf.send_transform(msgs::TransformStamped{{stamp - 0.06, "odom"}, "base_footprint", {{x - 0.001, 0, 0}, {}}});
    tf.send_transform(msgs::TransformStamped{{stamp, "odom"}, "base_footprint", {{x, 0, 0}, {}}});
    node.publish("camera/color/camera_info", lens("camera_color_optical_frame"), srf_engine::QOS_SENSOR_DATA);
    node.publish("camera/depth/camera_info", lens("camera_depth_optical_frame"), srf_engine::QOS_SENSOR_DATA);
    node.publish("camera/color/image_raw", picture, srf_engine::QOS_SENSOR_DATA);
    node.publish("camera/depth/image_rect_raw", depth(stamp + 0.004), srf_engine::QOS_SENSOR_DATA);
    tf.send_transform(msgs::TransformStamped{{stamp + 0.03, "odom"}, "base_footprint", {{x, 0, 0}, {}}});
  }
  void send(double x) { stamp += 0.2, send(x, color(stamp, x)); }
  msgs::DiagnosticStatus status() {
    std::lock_guard<std::mutex> lock(mutex);
    return last;
  }
  int value(const std::string& key) {
    for (const auto& v : status().values)
      if (v.key == key) return std::atoi(v.value.c_str());
    return -1;
  }
  void path(double from = 1e9) {  // every pose since then was at the origin (just the last one by default)
    msgs::Path m;
    m.header = {stamp, "map"};
    for (double t = std::min(from, stamp); t < stamp + 0.1; t += 0.2) {
      msgs::PoseStamped at;
      at.header = {t, "map"};
      m.poses.push_back(at);
    }
    node.publish("map_path", m, srf_engine::QOS_LATCHED);
  }
};
using srf_point_cloud_reconstruction::GaussianSplattingNode;

namespace splat = srf_point_cloud_reconstruction::splat;
enum Full { kRoom, kNoRoomForPhotos, kNoRoomForSplats, kDead };
std::atomic<int> full{kRoom}, held{0};  // held: GPU 메모리를 쥐고 있는 장치 수

// A GPU that runs out: like the real one, load gives the old values up before it asks for more
class SmallGpu final : public splat::SplatBackend {
 public:
  SmallGpu() { ++held; }
  ~SmallGpu() override { --held; }
  std::string name() const override { return "small gpu"; }
  void add(const splat::Photo& photo) override { fail(kNoRoomForPhotos), cpu_->add(photo); }
  void remove(std::size_t photo) override { cpu_->remove(photo); }
  void depth(std::size_t photo, std::vector<std::uint16_t>& mm) const override { fail(kDead), cpu_->depth(photo, mm); }
  void load(const splat::Values& values) override { lost_ = full == kNoRoomForSplats, fail(kNoRoomForSplats), cpu_->load(values); }
  void save(splat::Values& values) const override {
    if (lost_) throw std::runtime_error("the values are gone");
    fail(kDead), cpu_->save(values);
  }
  void moved(std::vector<float>& sums) const override { cpu_->moved(sums); }
  void draw(const splat::Camera<float>& camera, int degree, std::vector<float>& picture) override { fail(kDead), cpu_->draw(camera, degree, picture); }
  double learn(std::size_t photo, const splat::Camera<float>& camera, int degree, const std::array<float, 3>& gain, const splat::Weights& weights, std::array<float, 3>& pull) override {
    return fail(kDead), cpu_->learn(photo, camera, degree, gain, weights, pull);
  }
  void gradient(std::vector<float>& out) const override { cpu_->gradient(out); }
  void adjust(const std::vector<float>& rates, int count) override { cpu_->adjust(rates, count); }

 private:
  static void fail(int kind) {
    if (full == kind || full == kDead) throw std::runtime_error("CL_MEM_OBJECT_ALLOCATION_FAILURE");
  }
  std::unique_ptr<splat::SplatBackend> cpu_ = splat::make_cpu_backend();
  bool lost_ = false;
};
struct SmallGpus {  // while this lives, trainers learn on a SmallGpu
  SmallGpus() { full = kRoom, splat::backend_for_tests = [] { return std::make_unique<SmallGpu>(); }; }
  ~SmallGpus() { full = kRoom, splat::backend_for_tests = nullptr; }
};
}  // namespace

// The splats give way: when the GPU is full they stop and give all of it back to SLAM and the map, but what was learned can still be saved
SRF_TEST(gaussian_splatting_node_gives_the_gpu_back_when_it_is_full) {
  for (const int kind : {kNoRoomForPhotos, kNoRoomForSplats, kDead}) {
    const SmallGpus gpus;
    srf_engine::Context context;
    GaussianSplattingNode node(context, "gaussian_splatting", {{"photo_period", 0.1}, {"fill_holes", std::string("none")}});
    World world(context);
    for (const std::size_t photos : {1U, 2U, 3U}) CHECK(wait_for([&] { world.send(0.3 * static_cast<double>(photos)), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node.stats().photos == photos; }));
    const auto had = node.stats().splats;
    CHECK(had > 100 && held == 1);
    full = kind;
    CHECK(wait_for([&] { world.send(2.0), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return world.status().level == 2; }));
    CHECK(world.status().message.find("ALLOCATION_FAILURE") != std::string::npos);
    CHECK(wait_for([&] { return held == 0; }, 2));
    world.path(10.2);  // a loop closed after it stopped: the photos still move with the map
    const auto file = std::filesystem::temp_directory_path() / "srf_gaussian_splatting_full.ply";
    std::filesystem::remove(file);
    CHECK_EQ(kind != kDead, (world.node.call_service<msgs::String, msgs::Bool>("gaussian_splatting/save", {file.string()}).data));
    srf_point_cloud_reconstruction::Splats saved;
    if (kind != kDead) CHECK(srf_point_cloud_reconstruction::read_splats(file.string(), saved) && saved.size() >= had);
    full = kRoom;
    CHECK((world.node.call_service<msgs::TriggerRequest, msgs::TriggerResponse>("gaussian_splatting/reset", {}).success));
    CHECK(wait_for([&] { world.send(0.3), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node.stats().photos >= 1 && held == 1; }));  // reset starts again on the GPU
  }
}

// The GPU can also fill up while the splats grow (every 100 steps from 600 on): what was about to be loaded is kept
SRF_TEST(splat_trainer_keeps_what_it_learned_when_growing_fails) {
  const SmallGpus gpus;
  srf_point_cloud_reconstruction::SplatTrainer trainer({}, {.steps = 20000, .sh_degree = 0, .max_splats = 5000});
  for (int i = 0; i < 6; ++i) {
    srf_point_cloud_reconstruction::SplatPhoto photo;
    photo.camera = lens("camera"), photo.map_from_camera.translation.x = 0.1 * i, photo.map_from_camera.rotation.w = 1.0;
    photo.image = color(0.0, 0.1 * i), photo.depth = depth(0.0);
    trainer.add(photo);
  }
  full = kNoRoomForSplats;
  CHECK_THROWS_AS([&] { while (trainer.steps_done() < 700) trainer.step(); }(), std::runtime_error);
  CHECK_EQ(600, trainer.steps_done());
  CHECK_EQ(0, held.load());
  CHECK(trainer.size() > 100 && trainer.splats().size() == trainer.size());
  CHECK_THROWS_AS(trainer.step(), std::runtime_error);  // the photos' colors are gone
}

// One picture that does not fit (bytes missing) costs that picture only
SRF_TEST(gaussian_splatting_node_drops_a_picture_that_does_not_fit) {
  srf_engine::Context context;
  GaussianSplattingNode node(context, "gaussian_splatting", {{"device", std::string("cpu")}, {"photo_period", 0.1}});
  World world(context);
  const auto cut = [&](double x) {
    world.stamp += 0.2;
    auto picture = color(world.stamp, x);
    picture.data.resize(picture.data.size() / 2);
    world.send(x, picture);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  };
  for (int i = 0; i < 10; ++i) cut(0.0);
  CHECK(wait_for([&] { return world.status().level == 1; }, 5));  // nothing but bad pictures: say so
  CHECK(wait_for([&] { world.send(0.1), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node.stats().photos > 0; }, 5));
  cut(0.3);
  const auto had = node.stats().photos;
  CHECK(wait_for([&] { world.send(0.5), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node.stats().photos > had; }, 5));
  CHECK(wait_for([&] { return world.status().level == 0 && world.value("photos_bad") >= 2; }, 5));
}

// Standing still must not use up the steps the rest of the walk needs
SRF_TEST(gaussian_splatting_node_keeps_steps_for_photos_to_come) {
  srf_engine::Context context;
  GaussianSplattingNode node(context, "gaussian_splatting", {{"device", std::string("cpu")}, {"photo_period", 0.1}, {"idle_after", 0.0}, {"steps", std::int64_t{400}}});
  World world(context);
  CHECK(wait_for([&] { world.send(0.0), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node.stats().photos == 1; }));
  CHECK(wait_for([&] { return node.stats().steps >= 200; }));
  std::this_thread::sleep_for(std::chrono::seconds(1));
  CHECK_EQ(200, node.stats().steps);
  CHECK(wait_for([&] { return world.status().message == "done (for 1 photo)" && world.value("steps_total") == 200; }, 5));
  CHECK(wait_for([&] { world.send(0.2), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node.stats().photos == 2; }));
  CHECK(wait_for([&] { return node.stats().steps == 400; }));
  CHECK(wait_for([&] { world.send(0.4), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return world.value("photos_unlearned") > 0; }));  // none left: say so
  CHECK(world.status().level == 1 && node.stats().photos == 2);
}

// A full store makes room by dropping the older of the two closest photos, and says so
SRF_TEST(gaussian_splatting_node_goes_on_when_the_photos_are_full) {
  srf_engine::Context context;
  GaussianSplattingNode node(context, "gaussian_splatting", {{"device", std::string("cpu")}, {"photo_period", 0.1}, {"max_photos", std::int64_t{3}}, {"idle_after", 0.0}});
  World world(context);
  CHECK_THROWS_AS(node.set_parameter("max_photos", std::int64_t{100000}), srf_engine::ParameterRejectedError);
  for (const double x : {0.0, 0.3, 0.6, 0.7, 1.1}) {
    for (int i = 0; i < 4; ++i) world.send(x), std::this_thread::sleep_for(std::chrono::milliseconds(300));
  }
  CHECK_EQ(std::size_t{3}, node.stats().photos);
  CHECK(wait_for([&] { return world.value("photos_thinned") == 2; }, 5));
  world.path();
  CHECK(wait_for([&] { return node.stats().steps == 600; }));
  node.set_parameter("max_photos", std::int64_t{1});
  CHECK(wait_for([&] { world.send(2.0), std::this_thread::sleep_for(std::chrono::milliseconds(300)); return node.stats().photos == 1; }));
}

// No GPU: say why and stop. A stopped node uses no CPU, whatever still arrives
SRF_TEST(gaussian_splatting_node_stops_without_the_gpu_and_sleeps) {
#if defined(SRF_ENGINE_HAS_OPENCL) && !defined(__APPLE__)
  srf_engine::Context context;
  GaussianSplattingNode node(context, "gaussian_splatting", {{"device", std::string("mps")}});  // an Apple GPU, here
  World world(context);
  CHECK(wait_for([&] { world.send(0.0), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return world.status().level == 2; }, 8));
  CHECK(world.status().message.find("GPU") != std::string::npos);
  world.path();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const auto before = std::clock();
  std::this_thread::sleep_for(std::chrono::seconds(1));
  CHECK(static_cast<double>(std::clock() - before) / CLOCKS_PER_SEC < 0.3);
#endif
}

// Removing the node waits for a save that is under way
SRF_TEST(gaussian_splatting_node_finishes_a_save_before_it_goes) {
  srf_engine::Context context;
  auto node = std::make_unique<GaussianSplattingNode>(context, "gaussian_splatting", std::map<std::string, srf_engine::ParamValue>{{"device", std::string("cpu")}, {"photo_period", 0.1}, {"fill_holes", std::string("full")}});
  World world(context);
  CHECK(wait_for([&] { world.send(0.0), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node->stats().photos > 0; }));
  const auto folder = std::filesystem::temp_directory_path() / "srf_gaussian_splatting_node_close";
  std::filesystem::create_directories(folder);
  {  // a surface large enough that filling takes a while: 6 m x 6 m
    srf_engine::PlyMesh faces;
    std::vector<std::array<float, 3>> points{{-3, -3, 1.5F}, {3, -3, 1.5F}, {3, 3, 1.5F}, {-3, 3, 1.5F}};
    faces.triangles = {{0, 1, 2}, {0, 2, 3}}, faces.fill = "full";
    CHECK(srf_engine::write_ply((folder / "surface.ply").string(), srf_engine::make_cloud(points, std::vector<std::array<std::uint8_t, 3>>(4, {90, 120, 30}), "map", 0.0), faces));
  }
  std::atomic<bool> saved{false}, done{false};
  std::thread saving([&] { saved = world.node.call_service<msgs::String, msgs::Bool>("gaussian_splatting/save", {(folder / "splats.ply").string()}).data, done = true; });
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  const bool under_way = !done;
  node.reset();
  const bool waited = std::filesystem::exists(folder / "splats.ply");
  saving.join();
  std::filesystem::remove_all(folder);
  CHECK(under_way && waited && saved);
}

SRF_TEST(align_depth_moves_depth_to_the_color_pixels) {
  auto image = depth(1.0);
  auto big = lens("camera_color_optical_frame");
  big.width = 160, big.height = 120, big.k = {140, 0, 79.5, 0, 140, 59.5, 0, 0, 1};
  const auto same = srf_point_cloud_reconstruction::align_depth(image, lens(""), big, {{0.15, 0, 0}, {}});  // 0.15 m to the right: 14 px at 1.5 m
  const auto at = [&](std::size_t u, std::size_t v) {
    std::uint16_t mm = 0;
    std::memcpy(&mm, &same.data[(v * 160 + u) * 2], 2);
    return static_cast<int>(mm);
  };
  int seen = 0;
  for (std::size_t u = 16; u < 158; ++u)
    for (std::size_t v = 2; v < 118; ++v) seen += at(u, v) == 1500;
  CHECK_EQ(142 * 116, seen);
  CHECK_EQ(0, at(5, 60));  // nothing was measured there
  image.encoding = "32FC1";
  CHECK_THROWS_AS(srf_point_cloud_reconstruction::align_depth(image, lens(""), big, {}), std::invalid_argument);
}

SRF_TEST(gaussian_splatting_node_learns_draws_saves_and_switches_off) {
  srf_engine::Context context;
  srf_point_cloud_reconstruction::GaussianSplattingNode node(context, "gaussian_splatting", {{"device", std::string("cpu")}, {"steps", std::int64_t{800}}, {"photo_period", 0.1}, {"image_period", 0.05}, {"idle_after", 0.0}, {"slam_status_topic", std::string("slam_status")}});
  srf_engine::Node world(context, "world");
  srf_tf::TransformBroadcaster tf(world);
  srf_tf::StaticTransformBroadcaster fixed(world);
  fixed.send_transform(msgs::TransformStamped{{0.0, "map"}, "odom", {}});
  fixed.send_transform(msgs::TransformStamped{{0.0, "base_footprint"}, "camera_color_optical_frame", {}});
  fixed.send_transform(msgs::TransformStamped{{0.0, "camera_color_optical_frame"}, "camera_depth_optical_frame", {}});
  std::atomic<int> pictures{0};
  world.subscribe<msgs::Image>("gaussian_splatting/image", [&](const msgs::Image& m) { pictures += m.width == 80 && m.encoding == "rgb8" && m.data.size() == 80 * 60 * 3; });
  const auto send = [&](double stamp, double x) {
    tf.send_transform(msgs::TransformStamped{{stamp - 0.06, "odom"}, "base_footprint", {{x - 0.001, 0, 0}, {}}});
    tf.send_transform(msgs::TransformStamped{{stamp, "odom"}, "base_footprint", {{x, 0, 0}, {}}});
    world.publish("camera/color/camera_info", lens("camera_color_optical_frame"), srf_engine::QOS_SENSOR_DATA);
    world.publish("camera/depth/camera_info", lens("camera_depth_optical_frame"), srf_engine::QOS_SENSOR_DATA);
    world.publish("camera/color/image_raw", color(stamp, x), srf_engine::QOS_SENSOR_DATA);
    world.publish("camera/depth/image_rect_raw", depth(stamp + 0.004), srf_engine::QOS_SENSOR_DATA);
    tf.send_transform(msgs::TransformStamped{{stamp + 0.03, "odom"}, "base_footprint", {{x, 0, 0}, {}}});
  };
  const auto save = [&](const std::string& path) { return world.call_service<msgs::String, msgs::Bool>("gaussian_splatting/save", {path}).data; };
  const auto folder = std::filesystem::temp_directory_path() / "srf_gaussian_splatting_node_test";
  std::filesystem::create_directories(folder);
  const auto file = (folder / "splats.ply").string();
  CHECK(!save(file));  // nothing to save yet
  double stamp = 10.0;
  for (std::size_t k = 0; k < 4; ++k) {
    const double x = 0.1 * static_cast<double>(k);
    CHECK(wait_for([&] {
      if (node.stats().photos <= k) send(stamp += 0.2, x);  // the first ones may come before the subscriptions are up
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      return node.stats().photos == k + 1;
    }));
  }
  send(stamp += 0.2, 0.3);  // has not moved: not another photo
  CHECK(wait_for([&] { return node.stats().steps == 800; }));
  CHECK_EQ(std::size_t{4}, node.stats().photos);
  CHECK(pictures > 0);
  CHECK(node.stats().splats > 100 && node.stats().loss < 0.1);
  CHECK(!save("not-a-ply.txt"));
  CHECK(save(file));
  srf_point_cloud_reconstruction::Splats splats;
  CHECK(srf_point_cloud_reconstruction::read_splats(file, splats));
  CHECK(splats.size() == node.stats().splats);
  {  // the saved map's surface, next to the .ply: a frame with a hole, 3 m to the side
    srf_engine::PlyMesh faces;
    std::vector<std::array<float, 3>> points;
    for (const float r : {0.3F, 0.1F})
      for (const auto& [x, y] : {std::pair{-r, -r}, std::pair{r, -r}, std::pair{r, r}, std::pair{-r, r}}) points.push_back({3 + x, y, 1.5F});
    for (std::uint32_t k = 0; k < 4; ++k) {
      const std::uint32_t next = (k + 1) % 4;
      faces.triangles.push_back({k, next, k + 4}), faces.triangles.push_back({next, next + 4, k + 4});
    }
    const auto surface = (folder / "surface.ply").string();
    const auto cloud = srf_engine::make_cloud(points, std::vector<std::array<std::uint8_t, 3>>(points.size(), {90, 120, 30}), "map", 0.0);
    const auto extra = [&] { return save(file) && srf_point_cloud_reconstruction::read_splats(file, splats) ? splats.size() - node.stats().splats : std::size_t{999999}; };
    faces.fill = "none";
    CHECK(srf_engine::write_ply(surface, cloud, faces));
    const auto ring = extra();  // full, but this map was not filled and has no keyframe clouds: the seen faces only
    CHECK(ring > 600 && ring < 1100);  // 0.32 m2
    node.set_parameter("fill_holes", std::string("0.5"));
    const auto closed = extra();
    CHECK(closed > ring + 50 && closed < ring + 160);  // 0.2 m x 0.2 m more
    node.set_parameter("fill_holes", std::string("0.1"));
    CHECK_EQ(ring, extra());
    faces.triangles.push_back({4, 5, 6}), faces.triangles.push_back({4, 6, 7}), faces.filled = 2, faces.fill = "full";
    CHECK(srf_engine::write_ply(surface, cloud, faces));
    node.set_parameter("fill_holes", std::string("full"));
    CHECK_EQ(closed, extra());
    node.set_parameter("fill_holes", std::string("none"));
    CHECK_EQ(std::size_t{0}, extra());
    CHECK_THROWS_AS(node.set_parameter("fill_holes", std::string("some")), srf_engine::ParameterRejectedError);
    CHECK_EQ(800, node.stats().steps);
  }
  msgs::Path path;  // SLAM moved everything 1 m along z
  path.header = {stamp, "map"};
  for (int k = 0; k <= 40; ++k) {
    msgs::PoseStamped at;
    at.header = {10.2 + (stamp - 10.2) * k / 40, "map"}, at.pose.position = {0, 0, 1};
    path.poses.push_back(at);
  }
  world.publish("map_path", path, srf_engine::QOS_LATCHED);
  srf_point_cloud_reconstruction::Splats moved;
  const auto height = [](const srf_point_cloud_reconstruction::Splats& s) {
    double sum = 0;
    for (const auto& p : s.positions) sum += p[2] / static_cast<double>(s.size());
    return sum;
  };
  CHECK(wait_for([&] { return save(file) && srf_point_cloud_reconstruction::read_splats(file, moved) && height(moved) > height(splats) + 0.5; }));
  std::filesystem::remove_all(folder);
  const auto emptied = world.call_service<msgs::TriggerRequest, msgs::TriggerResponse>("gaussian_splatting/reset", {});
  CHECK(emptied.success);
  CHECK(wait_for([&] { return node.stats().photos == 0; }));
  const auto photo_at = [&](double x) { return wait_for([&] { send(stamp += 0.2, x), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node.stats().photos > 0; }); };
  CHECK(photo_at(0.0));
  world.publish("slam_status", msgs::String{"idle"}, srf_engine::QOS_LATCHED);  // a new map: the photos belong to the old one
  CHECK(wait_for([&] { return node.stats().photos == 0; }));
  for (int i = 0; i < 5; ++i) send(stamp += 0.2, 0.1 * i), std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK_EQ(std::size_t{0}, node.stats().photos);
  world.publish("slam_status", msgs::String{"mapping"}, srf_engine::QOS_LATCHED);
  CHECK(photo_at(0.0));
  // the walk ended: images keep coming without poses. They are not waited for; learning goes on, and a new pose is taken up again
  for (int i = 0; i < 10; ++i) {
    stamp += 0.2;
    world.publish("camera/color/image_raw", color(stamp, 0.0), srf_engine::QOS_SENSOR_DATA), world.publish("camera/depth/image_rect_raw", depth(stamp + 0.004), srf_engine::QOS_SENSOR_DATA);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
  }
  CHECK(node.stats().no_pose <= 3);  // the first 0.5 s
  CHECK(wait_for([&] { return node.stats().steps == 200; }));
  const auto had = node.stats().photos;
  CHECK(wait_for([&] { stamp += 0.2, send(stamp, 0.1 * (stamp - 10)), std::this_thread::sleep_for(std::chrono::milliseconds(100)); return node.stats().photos > had; }));
  (void)world.call_service<msgs::TriggerRequest, msgs::TriggerResponse>("gaussian_splatting/reset", {});
  CHECK(wait_for([&] { return node.stats().photos == 0; }));
  node.set_parameter("enable_training", false);
  for (int i = 0; i < 5; ++i) send(stamp += 0.2, 1.0 + 0.1 * i), std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK_EQ(std::size_t{0}, node.stats().photos);
}
