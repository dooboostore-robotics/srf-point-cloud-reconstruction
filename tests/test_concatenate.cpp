// PointCloudConcatenateNode (concatenate_data): 두 센서 프레임의 클라우드 → output_frame 하나 (기하 · vp 필드), 움직임 보정 (odom 이 움직이는 TF), timeout
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "srf_engine/cloud_io.hpp"
#include "srf_engine/context.hpp"
#include "srf_engine/math.hpp"
#include "srf_engine/node.hpp"
#include "srf_engine/time/time.hpp"
#include "srf_point_cloud_reconstruction/nodes/point_cloud_concatenate_node.hpp"
#include "srf_tf/tf_topics.hpp"
#include "test_framework.hpp"

namespace {
using namespace srf_engine;
using Params = std::map<std::string, ParamValue>;
constexpr double kPi = 3.14159265358979323846;

msgs::Transform pose(double x, double y, double z, double roll, double pitch, double yaw) {
  msgs::Transform t;
  t.translation = {x, y, z};
  t.rotation = math::from_rpy(roll, pitch, yaw);
  return t;
}
// 몸 앞 · 뒤 0.1 m, 높이 0.3 m 의 카메라 (광학 프레임: z 앞 · x 오른쪽 · y 아래). 뒤 카메라는 180° 돌았다
const msgs::Transform kFront = math::compose(pose(0.1, 0.0, 0.3, 0.0, 0.0, 0.0), pose(0, 0, 0, -kPi / 2, 0, -kPi / 2));
const msgs::Transform kRear = math::compose(pose(-0.1, 0.0, 0.3, 0.0, 0.0, kPi), pose(0, 0, 0, -kPi / 2, 0, -kPi / 2));

struct Rig {
  std::shared_ptr<SimulatedTimeSource> clock = std::make_shared<SimulatedTimeSource>(10.0);
  Context context{[this] {
    Context::Options o;
    o.time_source = clock;
    return o;
  }()};
  Node io{context, "io"};
  srf_tf::StaticTransformBroadcaster statics{io};
  srf_tf::TransformBroadcaster tf{io};
  std::vector<msgs::PointCloud2> out;
  Subscription<msgs::PointCloud2> sub;

  Rig() {
    sub = io.subscribe<msgs::PointCloud2>("points", [this](const msgs::PointCloud2& m) { out.push_back(m); });
    send_static("base_link", "front_optical", kFront);
    send_static("base_link", "rear_optical", kRear);
  }
  void send_static(const std::string& parent, const std::string& child, const msgs::Transform& t) {
    msgs::TransformStamped s;
    s.header.frame_id = parent, s.child_frame_id = child, s.transform = t;
    statics.send_transform(s);
  }
  void send_odom(double stamp, const msgs::Transform& t) {
    msgs::TransformStamped s;
    s.header = {stamp, "odom"}, s.child_frame_id = "base_link", s.transform = t;
    tf.send_transform(s);
  }
  void cloud(const std::string& topic, const std::string& frame, double stamp, const std::vector<std::array<float, 3>>& points, bool rgb = true) {
    auto c = make_cloud(points, std::vector<std::array<std::uint8_t, 3>>(points.size(), {10, 20, 30}), frame, stamp);
    if (!rgb) c.fields.pop_back();  // rgb 필드 없는 클라우드
    io.publish("cam/" + topic, c);
  }
};

bool has_field(const msgs::PointCloud2& c, const std::string& name) {
  for (const auto& f : c.fields)
    if (f.name == name) return true;
  return false;
}

void check_point(const msgs::Vector3& expected, const std::array<float, 3>& got) {
  CHECK_NEAR(expected.x, got[0], 1e-5);  // 0.01 mm
  CHECK_NEAR(expected.y, got[1], 1e-5);
  CHECK_NEAR(expected.z, got[2], 1e-5);
}

const std::vector<std::array<float, 3>> kSeenFront{{0.0F, 0.0F, 2.0F}, {0.5F, -0.2F, 1.5F}};
const std::vector<std::array<float, 3>> kSeenRear{{-0.3F, 0.1F, 1.0F}};
}  // namespace

SRF_TEST(concatenate_merges_two_sensor_frames_into_base_link_with_viewpoints) {
  Rig rig;
  srf_point_cloud_reconstruction::PointCloudConcatenateNode node(
      rig.context, "concatenate_data", Params{{"input_topics", std::vector<std::string>{"cam/front", "cam/rear"}}, {"fixed_frame", std::string()}});
  rig.cloud("front", "front_optical", 10.00, kSeenFront);
  CHECK(rig.out.empty());  // 다른 입력을 기다린다
  rig.cloud("rear", "rear_optical", 10.02, kSeenRear);
  CHECK_EQ(1u, rig.out.size());
  if (rig.out.empty()) return;
  const auto& merged = rig.out[0];
  CHECK_EQ(std::string("base_link"), merged.header.frame_id);
  CHECK_NEAR(10.02, merged.header.stamp, 1e-12);  // 기준 시각 = 늦은 쪽
  CHECK(has_field(merged, "rgb"));
  std::vector<std::array<float, 3>> points, vp;
  std::vector<std::array<std::uint8_t, 3>> colors;
  CHECK(read_cloud(merged, points, colors));
  CHECK(read_viewpoints(merged, vp));
  CHECK_EQ(3u, points.size());
  if (points.size() != 3 || vp.size() != 3) return;
  // 앞 카메라가 2 m 앞에서 본 점 → 몸 앞 2.1 m · 높이 0.3 m
  check_point({2.1, 0.0, 0.3}, points[0]);
  check_point(math::apply(kFront, msgs::Vector3{0.5, -0.2, 1.5}), points[1]);
  check_point({-1.1, -0.3, 0.2}, points[2]);  // 뒤 카메라: 1 m 뒤, 카메라의 왼쪽 (x −0.3) 은 몸의 오른쪽 (−y), 아래 (y 0.1) 는 낮게
  check_point({0.1, 0.0, 0.3}, vp[0]);
  check_point({0.1, 0.0, 0.3}, vp[1]);
  check_point({-0.1, 0.0, 0.3}, vp[2]);
  CHECK(colors[2] == (std::array<std::uint8_t, 3>{10, 20, 30}));
}

SRF_TEST(concatenate_compensates_motion_through_the_fixed_frame) {
  Rig rig;
  srf_point_cloud_reconstruction::PointCloudConcatenateNode node(rig.context, "concatenate_data",
                                                                 Params{{"input_topics", std::vector<std::string>{"cam/front", "cam/rear"}}});
  // 몸이 odom 에서 1 m/s 로 앞으로 가며 1.5 rad/s 로 돈다 — 10.0 s 와 10.1 s 의 자세
  const auto at = [](double t) { return pose(1.0 * (t - 10.0), 0.0, 0.0, 0.0, 0.0, 1.5 * (t - 10.0)); };
  rig.send_odom(10.0, at(10.0));
  rig.send_odom(10.1, at(10.1));
  rig.cloud("front", "front_optical", 10.0, kSeenFront);
  rig.cloud("rear", "rear_optical", 10.1, kSeenRear);
  CHECK_EQ(1u, rig.out.size());
  if (rig.out.empty()) return;
  std::vector<std::array<float, 3>> points, vp;
  std::vector<std::array<std::uint8_t, 3>> colors;
  CHECK(read_cloud(rig.out[0], points, colors));
  CHECK(read_viewpoints(rig.out[0], vp));
  CHECK_NEAR(10.1, rig.out[0].header.stamp, 1e-12);
  if (points.size() != 3 || vp.size() != 3) return;
  // 10.0 s 에 앞 카메라가 본 점: odom 에 놓고 10.1 s 의 몸에서 본다
  const auto base_then_from_now = math::compose(math::inverse(at(10.1)), at(10.0));
  check_point(math::apply(base_then_from_now, math::apply(kFront, msgs::Vector3{0.0, 0.0, 2.0})), points[0]);
  check_point(math::apply(base_then_from_now, kFront.translation), vp[0]);  // 그때의 센서 자리
  check_point(math::apply(kRear, msgs::Vector3{-0.3, 0.1, 1.0}), points[2]);  // 기준 시각에 찍은 장은 그대로
  check_point({-0.1, 0.0, 0.3}, vp[2]);
  // 보정 없이 합쳤으면 0.1 s 에 0.1 m · 8.6° 어긋났다: 앞 점이 실제로 옮겨졌다
  CHECK(std::hypot(points[0][0] - 2.1, points[0][1]) > 0.2);
}

SRF_TEST(concatenate_publishes_what_arrived_after_the_timeout) {
  Rig rig;
  srf_point_cloud_reconstruction::PointCloudConcatenateNode node(
      rig.context, "concatenate_data",
      Params{{"input_topics", std::vector<std::string>{"cam/front", "cam/rear"}}, {"fixed_frame", std::string()}, {"timeout_sec", 0.1}, {"add_viewpoint", false}});
  rig.cloud("front", "front_optical", 10.0, kSeenFront);
  rig.clock->set(10.05);
  CHECK(rig.out.empty());  // 아직 timeout 안
  rig.clock->set(10.12);
  CHECK_EQ(1u, rig.out.size());  // 온 것만
  if (rig.out.empty()) return;
  CHECK_EQ(2u, rig.out[0].width);
  CHECK(!has_field(rig.out[0], "vp_x"));
  // 같은 입력이 두 번 오면 묶음이 둘: 앞 묶음은 뒤 카메라가 더 늦은 묶음에 들어 (다시 안 온다) 채워질 수 없게 되면 낸다
  rig.cloud("front", "front_optical", 10.13, kSeenFront);
  rig.cloud("front", "front_optical", 10.16, kSeenFront);
  CHECK_EQ(1u, rig.out.size());
  // rgb 가 없는 입력이 섞이면 rgb 를 뺀다
  rig.cloud("rear", "rear_optical", 10.17, kSeenRear, false);  // 시각이 더 가까운 10.16 묶음에 든다
  CHECK_EQ(3u, rig.out.size());
  if (rig.out.size() == 3) {
    CHECK_EQ(2u, rig.out[1].width);
    CHECK(std::abs(rig.out[1].header.stamp - 10.13) < 1e-9);
    CHECK(!has_field(rig.out[2], "rgb"));
    CHECK_EQ(3u, rig.out[2].width);
  }
  // 이미 낸 시각보다 이른 클라우드는 버린다 (받는 쪽은 시각이 늘어야 한다)
  rig.cloud("rear", "rear_optical", 10.15, kSeenRear);
  rig.clock->set(10.5);
  CHECK_EQ(3u, rig.out.size());
}

SRF_TEST(concatenate_matches_clouds_by_stamp_when_one_camera_arrives_in_bursts) {
  Rig rig;
  srf_point_cloud_reconstruction::PointCloudConcatenateNode node(
      rig.context, "concatenate_data",
      Params{{"input_topics", std::vector<std::string>{"cam/front", "cam/rear"}}, {"fixed_frame", std::string()}, {"timeout_sec", 0.15}, {"add_viewpoint", false}});
  // 앞 카메라 장이 몰려 온 뒤에 뒤 카메라 장이 온다 (같은 순간에 찍었다)
  for (const double t : {10.0, 10.1, 10.2}) rig.cloud("front", "front_optical", t, kSeenFront);
  CHECK(rig.out.empty());
  rig.cloud("rear", "rear_optical", 10.0, kSeenRear);
  rig.cloud("rear", "rear_optical", 10.1, kSeenRear);
  CHECK_EQ(2u, rig.out.size());
  for (std::size_t k = 0; k < rig.out.size(); ++k) {
    CHECK_EQ(3u, rig.out[k].width);  // 앞 둘 + 뒤 하나 — 같은 시각끼리
    CHECK(std::abs(rig.out[k].header.stamp - (10.0 + 0.1 * static_cast<double>(k))) < 1e-9);
  }
  rig.clock->set(10.2);  // 10.2 묶음은 뒤 카메라를 기다리다 timeout 에 온 것만
  CHECK_EQ(3u, rig.out.size());
  if (rig.out.size() == 3) CHECK_EQ(2u, rig.out[2].width);
}

SRF_TEST(concatenate_needs_input_topics) {
  Rig rig;
  CHECK_THROWS_AS(srf_point_cloud_reconstruction::PointCloudConcatenateNode(rig.context, "concatenate_data"), std::invalid_argument);
}
