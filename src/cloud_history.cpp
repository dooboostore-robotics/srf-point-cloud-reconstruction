#include "srf_point_cloud_reconstruction/cloud_history.hpp"

#include <algorithm>
#include <cmath>

#include "srf_engine/math.hpp"

namespace srf_point_cloud_reconstruction {
namespace {
namespace math = srf_engine::math;
using srf_engine::msgs::Transform;

double distance(const Transform& a, const Transform& b) { return std::hypot(a.translation.x - b.translation.x, a.translation.y - b.translation.y, a.translation.z - b.translation.z); }
double angle_deg(const Transform& a, const Transform& b) {
  const auto q = math::multiply(math::conjugate(a.rotation), b.rotation);
  return 2.0 * std::atan2(std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z), std::abs(q.w)) * 180.0 / math::kPi;
}
std::size_t size_of(const CloudHistory::Shot& shot) {
  std::size_t n = sizeof(shot);
  for (const auto& [at, bytes] : shot.views) n += sizeof(at) + bytes.capacity();
  return n;
}
}  // namespace

bool CloudHistory::spaced(const Shot& a, const Shot& b) const {
  const Transform from = math::compose(math::inverse(a.map_from_odom), a.map_from_cloud), to = math::compose(math::inverse(b.map_from_odom), b.map_from_cloud);  // odom 에서: loop 로 튄 것은 움직인 것이 아니다
  return distance(from, to) >= spacing_ || angle_deg(from, to) >= 50.0 * spacing_;
}

void CloudHistory::add(Shot shot, std::size_t limit_bytes) {
  if (!shots_.empty() && !spaced(shots_.back(), shot)) return;
  bytes_ += size_of(shot);
  shots_.push_back(std::move(shot));
  if (bytes_ > limit_bytes) thin(limit_bytes);
}

void CloudHistory::thin(std::size_t limit_bytes) {
  while (bytes_ > limit_bytes && shots_.size() > 1) {
    spacing_ = std::max(0.02, 2.0 * spacing_);
    std::vector<Shot> kept;
    for (auto& shot : shots_)
      if (kept.empty() || spaced(kept.back(), shot)) kept.push_back(std::move(shot));
    shots_ = std::move(kept), bytes_ = 0;
    for (const auto& shot : shots_) bytes_ += size_of(shot);
    if (spacing_ > 10.0) return;
  }
}

void CloudHistory::clear() { shots_.clear(), corrections_.clear(), bytes_ = 0, spacing_ = 0.0; }

bool CloudHistory::correct(const srf_engine::msgs::Path& path) {
  std::vector<std::pair<double, Transform>> corrections;
  for (const auto& pose : path.poses) {
    const double t = pose.header.stamp;
    const auto after = std::lower_bound(shots_.begin(), shots_.end(), t - 1e-6, [](const Shot& shot, double at) { return shot.stamp < at; });
    if (after == shots_.end()) continue;
    Transform odom_from_base = after->odom_from_base;
    if (std::abs(after->stamp - t) > 1e-6) {  // 그 장은 없다 (솎았거나 라이다의 시각이다): 앞뒤 장 사이로
      if (after == shots_.begin() || after->stamp - (after - 1)->stamp > 1.0) continue;
      odom_from_base = math::interpolate((after - 1)->odom_from_base, after->odom_from_base, (t - (after - 1)->stamp) / (after->stamp - (after - 1)->stamp));
    }
    Transform map_from_base;
    map_from_base.translation = {pose.pose.position.x, pose.pose.position.y, pose.pose.position.z}, map_from_base.rotation = pose.pose.orientation;
    corrections.emplace_back(t, math::compose(map_from_base, math::inverse(odom_from_base)));
  }
  if (corrections.empty()) return false;
  std::sort(corrections.begin(), corrections.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  corrections_ = std::move(corrections), corrected_until_ = path.header.stamp;
  return true;
}

Transform CloudHistory::corrected(std::size_t i) const {
  const Shot& shot = shots_[i];
  if (corrections_.empty() || shot.stamp < corrections_.front().first - 1.0 || shot.stamp > corrected_until_) return shot.map_from_cloud;  // 첫 keyframe 보다 훨씬 앞 (그 지도의 것이 아니다) · 고친 뒤에 쌓은 장
  const auto after = std::lower_bound(corrections_.begin(), corrections_.end(), shot.stamp - 1e-6, [](const auto& c, double at) { return c.first < at; });
  const Transform odom_from_cloud = math::compose(math::inverse(shot.map_from_odom), shot.map_from_cloud);
  const auto with = [&](const Transform& map_from_odom) { return math::compose(map_from_odom, odom_from_cloud); };
  if (after == corrections_.end()) return with(corrections_.back().second);
  if (after == corrections_.begin() || after->first - shot.stamp < 1e-6) return with(after->second);
  const auto before = after - 1;
  return math::interpolate(with(before->second), with(after->second), (shot.stamp - before->first) / (after->first - before->first));  // 두 고침을 자세에서 섞는다 (원점에서 멀어도 튀지 않게)
}

bool CloudHistory::moved() const {
  for (std::size_t i = 0; i < shots_.size(); ++i)
    if (const auto now = corrected(i); distance(now, shots_[i].map_from_cloud) > 0.01 || angle_deg(now, shots_[i].map_from_cloud) > 0.3) return true;
  return false;
}

void CloudHistory::settle() {
  for (std::size_t i = 0; i < shots_.size(); ++i) {
    const auto now = corrected(i);
    auto& shot = shots_[i];
    shot.map_from_odom = math::compose(math::compose(now, math::inverse(shot.map_from_cloud)), shot.map_from_odom);
    shot.map_from_cloud = now;
  }
}

}  // namespace srf_point_cloud_reconstruction
