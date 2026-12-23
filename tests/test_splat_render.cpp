// Splat rendering: every analytic gradient against finite differences (double, nothing cut off), and simple pictures with known answers
#include <cmath>
#include <vector>

#include "splat_render.hpp"
#include "test_framework.hpp"

namespace {
using namespace srf_point_cloud_reconstruction::splat;

struct Random {
  unsigned seed;
  double operator()(double low, double high) { return low + (high - low) * ((seed = seed * 1103515245U + 12345U) >> 16 & 0x7FFF) / 32768.0; }
};

Camera<double> camera_of(Random& random, int width, int height) {
  const double q[4] = {1.0, random(-0.2, 0.2), random(-0.2, 0.2), random(-0.2, 0.2)};
  Camera<double> camera;
  Math<double>::splat_rotation(q, camera.values.data());
  camera.values[9] = random(-0.1, 0.1), camera.values[10] = random(-0.1, 0.1), camera.values[11] = random(1.8, 2.2);
  camera.values[12] = 40, camera.values[13] = 43, camera.values[14] = width / 2.0 - 0.3, camera.values[15] = height / 2.0 + 0.2;
  camera.width = width, camera.height = height;
  return camera;
}

std::vector<double> scene(Random& random, int count, int degree) {
  std::vector<double> values;
  for (int i = 0; i < count; ++i) {
    for (int k = 0; k < 3; ++k) values.push_back(random(-0.5, 0.5));
    for (int k = 0; k < 3; ++k) values.push_back(std::log(random(0.06, 0.3)));
    for (int k = 0; k < 4; ++k) values.push_back(random(-1, 1));
    values.push_back(random(-1.5, 1.0));
    for (int k = 0; k < 3; ++k) values.push_back(random(-0.8, 1.2));
    for (int k = kFixed; k < columns_of(degree); ++k) values.push_back(random(-0.1, 0.1));
  }
  return values;
}

// Largest difference between the analytic gradient and central differences, relative to the largest gradient of that column
double worst_gradient(int degree, const Weights& weights, int first, int last) {
  Random random{static_cast<unsigned>(11 + degree)};
  const Camera<double> camera = camera_of(random, 37, 29);
  std::vector<double> values = scene(random, 9, degree);
  values[0] = -1.6, values[1] = 1.4, values[3] = values[4] = values[5] = -0.9;  // one with its middle off the picture and its edge on it
  Target<double> target;
  for (int i = 0; i < camera.width * camera.height; ++i) {
    for (int c = 0; c < 3; ++c) target.rgb.push_back(random(0, 1));
    target.depth.push_back(i % 5 == 0 ? 0.0 : random(1.2, 2.9));
  }
  const std::array<double, 3> gain{1.1, 0.9, 1.05};
  Renderer<double> renderer;
  renderer.cut = 30;
  renderer.learn(values, degree, degree, camera, target, gain, weights);
  const std::vector<double> exact = renderer.gradient;
  const std::array<double, 3> pull = renderer.gain_gradient;
  const auto loss = [&](const std::array<double, 3>& g) { return renderer.learn(values, degree, degree, camera, target, g, weights); };
  const int columns = columns_of(degree);
  double worst = 0.0;
  for (int column = first; column < std::min(last, columns); ++column) {
    double largest = 0.0, off = 0.0;
    for (std::size_t i = static_cast<std::size_t>(column); i < values.size(); i += static_cast<std::size_t>(columns)) {
      const double kept = values[i], h = 1e-6;
      values[i] = kept + h;
      const double up = loss(gain);
      values[i] = kept - h;
      const double down = loss(gain);
      values[i] = kept;
      largest = std::max(largest, std::abs(exact[i])), off = std::max(off, std::abs((up - down) / (2 * h) - exact[i]));
    }
    CHECK(largest > 1e-7);
    worst = std::max(worst, off / largest);
  }
  for (std::size_t c = 0; c < 3; ++c) {
    auto up = gain, down = gain;
    up[c] *= std::exp(1e-6), down[c] *= std::exp(-1e-6);
    worst = std::max(worst, std::abs((loss(up) - loss(down)) / 2e-6 - pull[c]) / std::abs(pull[c]));
  }
  return worst;
}
}  // namespace

SRF_TEST(splat_gradients_match_finite_differences) {
  CHECK(worst_gradient(0, {.ssim = 0.0, .depth = 0.0}, 0, 14) < 1e-3);   // L1 alone (kinks, hence the looser bound)
  CHECK(worst_gradient(0, {.ssim = 1.0, .depth = 0.0}, 0, 14) < 1e-5);   // SSIM alone is smooth
  CHECK(worst_gradient(0, {.ssim = 0.2, .depth = 0.3}, 0, 14) < 1e-3);
  CHECK(worst_gradient(3, {.ssim = 0.2, .depth = 0.3}, 3, 1000) < 1e-3);  // all but the position: how the view direction turns with it is left out
}

SRF_TEST(splat_picture_has_the_known_color_depth_and_order) {
  Camera<double> camera;
  camera.values = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 100, 100, 20, 20};
  camera.width = 41, camera.height = 41;
  const auto splat = [](double x, double z, double size, double opacity, double r, double g) {
    std::vector<double> v{x, 0, z, std::log(size), std::log(size), std::log(size), 1, 0, 0, 0, std::log(opacity / (1 - opacity))};
    for (const double c : {r, g, 0.0}) v.push_back((c - 0.5) / 0.28209479177387814);
    return v;
  };
  std::vector<double> values = splat(0, 2, 0.1, 0.6, 0, 1);  // the far one first in memory
  const auto near = splat(0, 1, 0.05, 0.5, 1, 0);
  values.insert(values.end(), near.begin(), near.end());
  Renderer<double> renderer;
  renderer.draw(values, 0, 0, camera);
  const double* middle = &renderer.picture[(20 * 41 + 20) * kChannels];
  CHECK_NEAR(0.5, middle[0], 1e-9);
  CHECK_NEAR(0.3, middle[1], 1e-9);
  CHECK_NEAR(0.5 * 1 + 0.3 * 2, middle[3], 1e-9);
  CHECK_NEAR(0.8, middle[4], 1e-9);
  const double* beside = &renderer.picture[(20 * 41 + 25) * kChannels];  // 5 px = one sigma of both (5 px wide), plus the 0.3 px² prefilter
  const double w = std::exp(-0.5 * 25 / 25.3);
  CHECK_NEAR(0.5 * w, beside[0], 1e-9);
  CHECK_NEAR(0.6 * w * (1 - 0.5 * w), beside[1], 1e-9);
}

SRF_TEST(splat_long_thin_and_close_stays_finite_in_float) {
  Random random{21};
  double worst = 0.0;
  for (int round = 0; round < 200; ++round) {
    const double turn = random(0.1, 1.4);
    std::vector<double> exact{0, 0, random(0.15, 0.5), std::log(random(1, 30)), std::log(1e-4), std::log(1e-4), std::cos(turn / 2), 0, 0, std::sin(turn / 2), 3, 1, 1, 1};
    Camera<double> camera;
    camera.values = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 600, 600, 32, 32};
    camera.width = camera.height = 64;
    Camera<float> single;
    std::copy(camera.values.begin(), camera.values.end(), single.values.begin());
    single.width = single.height = 64;
    Target<float> target;
    target.rgb.assign(64 * 64 * 3, 0.2F);
    Renderer<float> rough;
    Renderer<double> fine;
    fine.draw(exact, 0, 0, camera);
    CHECK(std::isfinite(rough.learn({exact.begin(), exact.end()}, 0, 0, single, target, {1, 1, 1}, {})));
    for (const float g : rough.gradient) CHECK(std::isfinite(g));
    for (std::size_t i = 0; i < fine.picture.size(); ++i) worst = std::max(worst, std::abs(fine.picture[i] - rough.picture[i]));
  }
  CHECK(worst < 0.1);
}

SRF_TEST(splat_rolling_shutter_moves_each_row_with_the_camera) {
  Camera<double> camera;
  camera.values = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 600, 600, 424, 240, 3e-5, 6e-5, -3e-5, 3e-5, 0, 2e-5};
  camera.width = 848, camera.height = 480;
  for (const double v : {-0.35, -0.1, 0.0, 0.2, 0.37}) {
    const double x[3] = {0.3, v * 1.5, 1.5};
    double row = 0, exact[2] = {};
    for (int i = 0; i < 20; ++i) {  // the row at which the moving camera really reads the point
      double y[3];
      const double* m = &camera.values[16];
      for (int k = 0; k < 3; ++k) y[k] = x[k] + row * (m[(k + 1) % 3] * x[(k + 2) % 3] - m[(k + 2) % 3] * x[(k + 1) % 3] + m[3 + k]);
      exact[0] = 600 * y[0] / y[2] + 424, exact[1] = 600 * y[1] / y[2] + 240;
      row = exact[1] - 240;
    }
    const std::vector<double> splat{x[0], x[1], x[2], -4, -4, -4, 1, 0, 0, 0, 2, 1, 1, 1};
    double flat[kFlat], reach[2];
    CHECK_EQ(1, Math<double>::splat_project(splat.data(), camera.values.data(), 3.0, flat, reach));
    CHECK_NEAR(exact[0], flat[0], 0.3);
    CHECK_NEAR(exact[1], flat[1], 0.3);
    CHECK(v == 0.0 || std::abs(exact[0] - 600 * x[0] / x[2] - 424) > 1);  // the motion matters here
  }
}
