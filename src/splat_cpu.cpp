#include "splat_backend.hpp"

namespace srf_point_cloud_reconstruction::splat {
namespace {

class CpuBackend final : public SplatBackend {
 public:
  [[nodiscard]] std::string name() const override { return "cpu"; }
  void add(const Photo& photo) override { photos_.push_back(photo); }
  void remove(std::size_t photo) override { photos_.erase(photos_.begin() + static_cast<std::ptrdiff_t>(photo)); }
  void depth(std::size_t photo, std::vector<std::uint16_t>& mm) const override { mm = photos_.at(photo).depth; }
  void load(const Values& values) override {
    values_ = values;
    moved_.assign(values.size() * 2, 0.0F);
  }
  void save(Values& values) const override { values = values_; }
  void moved(std::vector<float>& sums) const override { sums = moved_; }
  void draw(const Camera<float>& camera, int degree, std::vector<float>& picture) override {
    renderer_.draw(values_.values, values_.degree, degree, camera);
    picture = renderer_.picture;
  }
  double learn(std::size_t photo, const Camera<float>& camera, int degree, const std::array<float, 3>& gain, const Weights& weights, std::array<float, 3>& gain_gradient) override {
    const Photo& from = photos_.at(photo);
    target_.rgb.resize(from.rgb.size());
    target_.depth.resize(from.depth.size());
    std::transform(from.rgb.begin(), from.rgb.end(), target_.rgb.begin(), [](std::uint8_t v) { return static_cast<float>(v) / 255.0F; });
    std::transform(from.depth.begin(), from.depth.end(), target_.depth.begin(), [](std::uint16_t v) { return static_cast<float>(v) * 0.001F; });
    const double loss = renderer_.learn(values_.values, values_.degree, degree, camera, target_, gain, weights);
    gain_gradient = renderer_.gain_gradient;
    for (std::size_t i = 0; i < values_.size(); ++i) {
      if (renderer_.tiles.owned[i] == renderer_.tiles.owned[i + 1]) continue;
      moved_[i * 2] += std::hypot(renderer_.screen[i * 2] * static_cast<float>(camera.width) / 2, renderer_.screen[i * 2 + 1] * static_cast<float>(camera.height) / 2);
      moved_[i * 2 + 1] += 1.0F;
    }
    return loss;
  }
  void gradient(std::vector<float>& out) const override { out = renderer_.gradient; }
  void adjust(const std::vector<float>& rates, int count) override {
    const float first = 1 - std::pow(kBeta1, static_cast<float>(count)), second = 1 - std::pow(kBeta2, static_cast<float>(count));
    const std::size_t columns = rates.size();
    parallel((values_.size() + 4095) / 4096, [&](std::size_t chunk) {
      for (std::size_t i = chunk * 4096 * columns; i < std::min(values_.values.size(), (chunk + 1) * 4096 * columns); ++i) {
        const float g = renderer_.gradient[i];
        float &m = values_.first[i], &v = values_.second[i];
        m = kBeta1 * m + (1 - kBeta1) * g;
        v = kBeta2 * v + (1 - kBeta2) * g * g;
        values_.values[i] -= rates[i % columns] * (m / first) / (std::sqrt(v / second) + kAdamEpsilon);
      }
    });
  }

 private:
  std::vector<Photo> photos_;
  Values values_;
  std::vector<float> moved_;
  Renderer<float> renderer_;
  Target<float> target_;
};

}  // namespace

std::unique_ptr<SplatBackend> make_cpu_backend() { return std::make_unique<CpuBackend>(); }

}  // namespace srf_point_cloud_reconstruction::splat
