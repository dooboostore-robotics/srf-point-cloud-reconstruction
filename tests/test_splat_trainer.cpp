// SplatTrainer: the GPU gives the cpu's picture and gradients, training brings a made-up scene back, and wrong input is refused
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "splat_backend.hpp"
#include "srf_engine/math.hpp"
#include "srf_point_cloud_reconstruction/splat_map.hpp"
#include "test_framework.hpp"

namespace {
using namespace srf_point_cloud_reconstruction;

struct Random {
  unsigned seed;
  float operator()(float low, float high) { return low + (high - low) * static_cast<float>((seed = seed * 1103515245U + 12345U) >> 16 & 0x7FFF) / 32768.0F; }
};

// A wavy wall with stripes and dots, 2 m x 1.4 m, seen from about 1.5 m
TsdfMesh wall(Random& random, float noise) {
  TsdfMesh mesh;
  const int across = 81, down = 57;
  for (int y = 0; y < down; ++y)
    for (int x = 0; x < across; ++x) {
      const float u = static_cast<float>(x) * 0.025F - 1.0F, v = static_cast<float>(y) * 0.025F - 0.7F;
      mesh.positions.push_back({u + random(-noise, noise), v + random(-noise, noise), 1.5F + 0.1F * std::sin(4 * u) + random(-noise, noise)});
      mesh.normals.push_back({0, 0, -1});
      const auto byte = [](float c) { return static_cast<std::uint8_t>(std::fmin(std::fmax(c, 0.0F), 1.0F) * 255); };
      mesh.colors.push_back({byte(0.5F + 0.45F * std::sin(14 * u)), byte(0.5F + 0.45F * std::cos(11 * v)), byte(std::sin(9 * u) * std::sin(9 * v) > 0.3F ? 0.9F : 0.2F)});
      if (x + 1 < across && y + 1 < down) {
        const auto i = static_cast<std::uint32_t>(y * across + x), w = static_cast<std::uint32_t>(across);
        mesh.triangles.push_back({i, i + 1, i + w}), mesh.triangles.push_back({i + 1, i + w + 1, i + w});
      }
    }
  return mesh;
}

srf_engine::msgs::CameraInfo lens() {
  srf_engine::msgs::CameraInfo info;
  info.width = 160, info.height = 120;
  info.k = {130, 0, 79.6, 0, 131, 60.3, 0, 0, 1};
  return info;
}

srf_engine::msgs::Transform pose(Random& random) {
  srf_engine::msgs::Transform t;
  t.translation = {random(-0.5F, 0.5F), random(-0.3F, 0.3F), random(-0.2F, 0.2F)};
  t.rotation = srf_engine::math::from_axis_angle({random(-1, 1), random(-1, 1), 0.2}, random(-0.2F, 0.2F));
  return t;
}

SplatPhoto photo_of(const SplatPicture& picture, const srf_engine::msgs::Transform& at, const std::array<float, 3>& gain) {
  SplatPhoto photo;
  photo.camera = lens(), photo.map_from_camera = at;
  photo.image.width = photo.depth.width = 160, photo.image.height = photo.depth.height = 120;
  photo.image.encoding = "rgb8", photo.depth.encoding = "16UC1";
  for (std::size_t i = 0; i < picture.rgb.size(); ++i) photo.image.data.push_back(static_cast<std::uint8_t>(std::fmin(255.0F, static_cast<float>(picture.rgb[i]) * gain[i % 3])));
  for (std::size_t i = 0; i < picture.depth.size(); ++i) {
    const auto mm = static_cast<std::uint16_t>(picture.cover[i] > 0.9F ? picture.depth[i] * 1000 : 0);
    photo.depth.data.push_back(static_cast<std::uint8_t>(mm & 255)), photo.depth.data.push_back(static_cast<std::uint8_t>(mm >> 8));
  }
  return photo;
}

double psnr(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
  double sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += (a[i] - b[i]) * (a[i] - b[i]);
  return 10 * std::log10(255.0 * 255.0 * static_cast<double>(a.size()) / std::fmax(sum, 1e-9));
}

// Photos of solid splats (the truth), training from noisy faint gray ones; returns PSNR on views not trained on
void bring_back(const std::string& device, int steps) {
  Random random{5};
  Splats truth = initial_splats(wall(random, 0));
  for (float& o : truth.opacities) o = 4.0F;
  const SplatTrainer scene(truth, {.steps = 1, .sh_degree = 0, .device = "cpu"});
  Splats start = initial_splats(wall(random, 0.012F));
  for (float& h : start.harmonics) h *= 0.2F;
  SplatTrainer trainer(start, {.steps = steps, .sh_degree = 1, .max_splats = 20000, .device = device});
  std::vector<std::array<float, 3>> gains;
  for (int i = 0; i < 16; ++i) {
    const auto at = pose(random);
    const float g = random(0.75F, 1.0F);
    gains.push_back({g, g * random(0.95F, 1.0F), g});
    trainer.add(photo_of(scene.picture(lens(), at), at, gains.back()));
  }
  std::vector<srf_engine::msgs::Transform> unseen;
  for (int i = 0; i < 4; ++i) unseen.push_back(pose(random));
  std::array<double, 3> level{};  // the trainer cannot know the common brightness: gains are only relative
  for (const auto& g : gains)
    for (std::size_t c = 0; c < 3; ++c) level[c] += std::log(g[c]) / 16;
  const auto score = [&] {
    double sum = 0;
    for (const auto& at : unseen) {
      auto real = scene.picture(lens(), at).rgb;
      for (std::size_t i = 0; i < real.size(); ++i) real[i] = static_cast<std::uint8_t>(real[i] * std::exp(level[i % 3]));
      sum += psnr(real, trainer.picture(lens(), at).rgb) / 4;
    }
    return sum;
  };
  const double before = score();
  double loss = 0, first = 0;
  for (int i = 0; i < steps; ++i) {
    loss = trainer.step();
    if (i == 0) first = loss;
  }
  const double after = score();
  std::printf("  %s: %d steps, loss %.4f -> %.4f, unseen views %.1f -> %.1f dB, %zu splats\n", trainer.backend_name().c_str(), steps, first, loss, before, after, trainer.size());
  CHECK(after > 28 && after > before + 8);
  for (std::size_t i = 0; i < gains.size(); ++i)
    for (std::size_t c = 0; c < 3; ++c) CHECK_NEAR(gains[i][c] / std::exp(level[c]), trainer.gain(i)[c], 0.04);
}
}  // namespace

SRF_TEST(splat_training_brings_a_made_up_scene_back_on_the_cpu) { bring_back("cpu", 800); }

// A wall 1.5 m ahead was photographed: a filled square in front of it would block the photo, one beside the view fills a hole
SRF_TEST(splat_trainer_fills_only_what_no_photo_looked_through) {
  Random random{51};
  Splats truth = initial_splats(wall(random, 0.005F));
  for (float& o : truth.opacities) o = 4.0F;
  SplatTrainer trainer(truth, {.steps = 10, .sh_degree = 1, .device = "cpu"});
  trainer.add(photo_of(trainer.picture(lens(), {}), {}, {1, 1, 1}));
  const auto square = [](float x, float z) {  // 0.2 m, one color
    TsdfMesh mesh;
    mesh.positions = {{x, 0, z}, {x + 0.2F, 0, z}, {x + 0.2F, 0.2F, z}, {x, 0.2F, z}};
    mesh.normals.assign(4, {0, 0, -1}), mesh.colors.assign(4, {255, 0, 51});
    mesh.triangles = {{0, 1, 2}, {0, 2, 3}}, mesh.filled = 2;
    return mesh;
  };
  const std::size_t before = trainer.size();
  const Splats beside = trainer.filled(square(3.0F, 1.5F));
  CHECK(beside.size() > before + 80 && beside.size() < before + 160);  // 100 cells of 2 cm
  CHECK_EQ(beside.size() * beside.harmonics_per_splat(), beside.harmonics.size());
  CHECK_NEAR(1.0, 0.5 + 0.28209479 * beside.harmonics[before * beside.harmonics_per_splat()], 0.01);
  CHECK_NEAR(1.5, beside.positions.back()[2], 1e-5);
  CHECK_EQ(before, trainer.filled(square(-0.1F, 0.8F)).size());  // in front of the wall, in view
  CHECK_EQ(before, trainer.filled(wall(random, 0)).size());      // where the wall already is
  auto seen = square(3.0F, 1.5F);
  seen.filled = 0;
  CHECK_EQ(beside.size(), trainer.filled(seen).size());  // a seen face counts as much as a filled one
  CHECK_EQ(before, trainer.size());  // what is being learned stays as it was
}

namespace {
double solid_share(const Splats& splats) {  // of the splats, how many hide what is behind them
  return static_cast<double>(std::count_if(splats.opacities.begin(), splats.opacities.end(), [](float o) { return o > -2.0F; })) / static_cast<double>(splats.size());
}
}  // namespace

// Photos that come one by one, each learned before the next, still add detail
SRF_TEST(splat_trainer_grows_when_photos_come_slowly) {
  Random random{81};
  Splats truth = initial_splats(wall(random, 0));
  for (float& o : truth.opacities) o = 4.0F;
  const SplatTrainer scene(truth, {.steps = 1, .sh_degree = 0, .device = "cpu"});
  SplatTrainer trainer({}, {.steps = 20000, .sh_degree = 0, .max_splats = 20000, .device = "cpu"});
  std::size_t before = 0;
  for (int i = 0; i < 6; ++i) {
    const auto at = pose(random);
    trainer.add(photo_of(scene.picture(lens(), at), at, {1, 1, 1}));
    CHECK_EQ(200 * (i + 1), trainer.steps_total());
    before = trainer.size();
    while (trainer.steps_done() < trainer.steps_total()) trainer.step();
  }
  CHECK(trainer.size() > before + 50);
}

// Standing in one spot the scene counts as 1 m, but plain walls are made of splats over 10 cm: they stay, before the first opacity reset (600) and after it (3100)
SRF_TEST(splat_trainer_keeps_large_splats) {
  Random random{61};
  Splats large = initial_splats(wall(random, 0));
  for (auto& s : large.scales) s = {std::log(0.2F), std::log(0.2F), std::log(0.01F)};
  for (float& o : large.opacities) o = 4.0F;
  SplatTrainer trainer(large, {.steps = 6400, .sh_degree = 0, .max_splats = 5000, .device = "cpu"});
  const auto plain = trainer.picture(lens(), {});
  for (int i = 0; i < 32; ++i) trainer.add(photo_of(plain, {}, {1, 1, 1}));
  for (const int at : {599, 601, 3099, 3101}) {
    while (trainer.steps_done() < at) trainer.step();
    const Splats left = trainer.splats();
    const auto many = std::count_if(left.scales.begin(), left.scales.end(), [](const auto& s) { return s[0] > std::log(0.1F); });
    std::printf("  step %d: %d of %zu over 10 cm\n", at, static_cast<int>(many), left.size());
    CHECK(many > static_cast<std::ptrdiff_t>(large.size() / 10));
  }
}

// Every 3000 steps all opacities are set to 0.01 and learned again: that is not what a save or a new photo should see
SRF_TEST(splat_trainer_looks_the_same_right_after_the_opacity_reset) {
  Random random{71};
  Splats truth = initial_splats(wall(random, 0));
  for (float& o : truth.opacities) o = 4.0F;
  const SplatTrainer scene(truth, {.steps = 1, .sh_degree = 0, .device = "cpu"});
  SplatTrainer trainer({}, {.steps = 6400, .sh_degree = 0, .max_splats = 100000, .device = "cpu"});
  const auto photo_at = [&](const srf_engine::msgs::Transform& at) { return photo_of(scene.picture(lens(), at), at, {1, 1, 1}); };
  const srf_engine::msgs::Transform seen = pose(random);
  for (int i = 0; i < 32; ++i) trainer.add(photo_at(i == 0 ? seen : pose(random)));
  while (trainer.steps_done() < 2999) trainer.step();
  const double solid = solid_share(trainer.splats());
  trainer.step();
  CHECK(solid > 0.3);
  CHECK_NEAR(solid, solid_share(trainer.splats()), 0.02);
  const std::size_t before = trainer.size();
  trainer.add(photo_at(seen));  // known already
  std::printf("  %zu splats, %zu more for a photo of what is known\n", before, trainer.size() - before);
  CHECK(before < 95000 && trainer.size() < before + 20);
}

SRF_TEST(splat_harmonics_turn_matches_the_basis) {
  Random random{17};
  const float q[4] = {random(-1, 1), random(-1, 1), random(-1, 1), random(-1, 1)}, still[22] = {};
  float r[9];
  splat::Math<float>::splat_rotation(q, r);
  const auto turn = splat::harmonics_turn(r, 3);
  std::vector<float> c, turned(15, 0.0F);
  for (int i = 0; i < 15; ++i) c.push_back(random(-1, 1));
  for (std::size_t i = 0; i < 225; ++i) turned[i / 15] += turn[i] * c[i % 15];
  for (int k = 0; k < 20; ++k) {
    const float d[3] = {random(-1, 1), random(-1, 1), random(-1, 1)};
    const float e[3] = {r[0] * d[0] + r[1] * d[1] + r[2] * d[2], r[3] * d[0] + r[4] * d[1] + r[5] * d[2], r[6] * d[0] + r[7] * d[1] + r[8] * d[2]};
    float from[15], to[15];
    splat::Math<float>::splat_basis(d, still, 3, from), splat::Math<float>::splat_basis(e, still, 3, to);
    CHECK_NEAR(std::inner_product(c.begin(), c.end(), from, 0.0F), std::inner_product(turned.begin(), turned.end(), to, 0.0F), 1e-4);
  }
}

// A color that depends on the direction turns with the splat
SRF_TEST(splat_trainer_turns_the_view_dependent_color_too) {
  Random random{31};
  const SplatTrainer scene(initial_splats(wall(random, 0)), {.steps = 1, .sh_degree = 0, .device = "cpu"});
  SplatTrainer trainer({}, {.steps = 2000, .sh_degree = 1, .device = "cpu"});
  std::vector<srf_engine::msgs::Transform> before{pose(random), pose(random)}, after;
  for (std::size_t k = 0; k < 2; ++k) {
    auto picture = scene.picture(lens(), before[k]);
    for (float& c : picture.cover) c = 1.0F;
    for (std::size_t i = 0; i < picture.rgb.size(); ++i) picture.rgb[i] = static_cast<std::uint8_t>(40 + (i / 3 % 160 + 160 * k) / 2 + picture.rgb[i] / 8);
    trainer.add(photo_of(picture, before[k], {1, 1, 1}));
  }
  for (int i = 0; i < 1400; ++i) trainer.step();
  const auto old = trainer.picture(lens(), before[1]).rgb;
  srf_engine::msgs::Transform change;
  change.translation = {0.3, -1.2, 0.5}, change.rotation = srf_engine::math::from_axis_angle({0.2, 1, -0.4}, 2.0);
  for (const auto& at : before) after.push_back(srf_engine::math::compose(change, at));
  trainer.move(after);
  const double same = psnr(old, trainer.picture(lens(), after[1]).rgb);
  std::printf("  moved picture %.1f dB\n", same);
  CHECK(same > 45);
}

SRF_TEST(splat_trainer_moves_what_a_photo_placed_with_the_photo) {
  Random random{31};
  const SplatTrainer scene(initial_splats(wall(random, 0)), {.steps = 1, .sh_degree = 0, .device = "cpu"});
  SplatTrainer trainer({}, {.steps = 2000, .sh_degree = 0, .device = "cpu"});
  std::vector<srf_engine::msgs::Transform> before{pose(random), pose(random)}, after;
  for (const auto& at : before) {
    auto picture = scene.picture(lens(), at);
    for (float& c : picture.cover) c = 1.0F;
    trainer.add(photo_of(picture, at, {1, 1, 1}));
  }
  for (int i = 0; i < 30; ++i) trainer.step();
  const auto old = trainer.picture(lens(), before[1]).rgb;
  srf_engine::msgs::Transform change;
  change.translation = {0.3, -1.2, 0.5}, change.rotation = srf_engine::math::from_axis_angle({0.2, 1, -0.4}, 0.7);
  for (const auto& at : before) after.push_back(srf_engine::math::compose(change, at));
  trainer.move(after);
  CHECK(psnr(old, trainer.picture(lens(), after[1]).rgb) > 45);
  CHECK(psnr(old, trainer.picture(lens(), before[1]).rgb) < 25);
  const double loss = trainer.step();
  CHECK(loss < 0.2);
  CHECK_THROWS_AS(trainer.move({}), std::invalid_argument);
}

#ifdef SRF_ENGINE_HAS_OPENCL
SRF_TEST(splat_training_brings_a_made_up_scene_back_on_the_gpu) {
  std::string log;
  if (splat::make_opencl_backend("auto", log) == nullptr) return;
  bring_back("auto", 800);
}

SRF_TEST(splat_gpu_matches_cpu) {
  std::string log;
  const auto gpu = splat::make_opencl_backend("auto", log), cpu = splat::make_cpu_backend();
  if (gpu == nullptr) {
    std::printf("  no GPU: %s\n", log.c_str());
    return;
  }
  Random random{3};
  splat::Values values;
  values.degree = 3;
  for (int i = 0; i < 5000; ++i) {
    for (int k = 0; k < 2; ++k) values.values.push_back(random(-1.5F, 1.5F));
    values.values.push_back(random(-0.5F, 3));  // some behind the camera
    for (int k = 0; k < 3; ++k) values.values.push_back(std::log(random(0.003F, 0.08F)));
    for (int k = 0; k < 4; ++k) values.values.push_back(random(-1, 1));
    values.values.push_back(random(-3, 4));
    for (int k = 0; k < 3; ++k) values.values.push_back(random(-1.5F, 1.5F));
    for (int k = splat::kFixed; k < splat::columns_of(3); ++k) values.values.push_back(random(-0.2F, 0.2F));
  }
  values.first.assign(values.values.size(), 0), values.second = values.first;
  splat::Camera<float> camera;
  camera.values = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0.1F, 0, 0.2F, 150, 155, 100, 70};
  camera.width = 201, camera.height = 139;  // not a whole number of tiles
  splat::Photo photo{201, 139, {}, {}};
  for (int i = 0; i < 201 * 139; ++i) {
    for (int c = 0; c < 3; ++c) photo.rgb.push_back(static_cast<std::uint8_t>(random(0, 255)));
    photo.depth.push_back(static_cast<std::uint16_t>(i % 7 == 0 ? 0 : random(500, 3000)));
  }
  std::vector<float> pictures[2], gradients[2], moved[2];
  splat::Values after[2];
  double losses[2];
  std::array<float, 3> pulls[2];
  int at = 0;
  for (splat::SplatBackend* backend : {cpu.get(), gpu.get()}) {
    backend->add(photo), backend->load(values);
    backend->draw(camera, 3, pictures[at]);
    losses[at] = backend->learn(0, camera, 3, {1.1F, 0.9F, 1.0F}, {0.2, 0.2}, pulls[at]);
    backend->gradient(gradients[at]), backend->moved(moved[at]);
    backend->adjust(std::vector<float>(static_cast<std::size_t>(splat::columns_of(3)), 0.001F), 1);
    backend->save(after[at++]);
  }
  float picture = 0;
  for (std::size_t i = 0; i < pictures[0].size(); ++i) picture = std::fmax(picture, std::fabs(pictures[0][i] - pictures[1][i]));
  double off = 0, all = 0;
  for (std::size_t i = 0; i < gradients[0].size(); ++i) off += std::pow(gradients[0][i] - gradients[1][i], 2), all += std::pow(gradients[0][i], 2);
  std::printf("  %s: picture off by %.1e, gradient by %.1e of its size, loss %.6f / %.6f\n", gpu->name().c_str(), picture, std::sqrt(off / all), losses[0], losses[1]);
  CHECK(picture < 2e-3F && std::sqrt(off / all) < 1e-3);
  CHECK_NEAR(losses[0], losses[1], 1e-4);
  for (std::size_t c = 0; c < 3; ++c) CHECK_NEAR(pulls[0][c], pulls[1][c], 1e-4);
  double drift = 0;
  for (std::size_t i = 0; i < moved[0].size(); ++i) drift += std::fabs(moved[0][i] - moved[1][i]) / (1e-3 + std::fabs(moved[0][i]));
  CHECK(drift / static_cast<double>(moved[0].size()) < 1e-2);
  CHECK(after[1].values.size() == values.values.size() && after[1].second != values.second);
}
#endif

SRF_TEST(splat_trainer_refuses_what_it_cannot_use) {
  Random random{9};
  const Splats splats = initial_splats(wall(random, 0));
  Splats broken = splats;
  broken.scales.pop_back();
  CHECK_THROWS_AS(SplatTrainer{broken}, std::invalid_argument);
  CHECK_THROWS_AS((SplatTrainer({}, {.device = "cpu"}).step()), std::logic_error);
  CHECK_THROWS_AS(SplatTrainer(splats, {.sh_degree = 4}), std::invalid_argument);
  SplatTrainer trainer(splats, {.device = "cpu"});
  CHECK_THROWS_AS(trainer.step(), std::logic_error);
  const auto good = photo_of(trainer.picture(lens(), {}), {}, {1, 1, 1});
  auto bad = good;
  bad.image.encoding = "bgr8";
  CHECK_THROWS_AS(trainer.add(bad), std::invalid_argument);
  bad = good, bad.image.data.pop_back();
  CHECK_THROWS_AS(trainer.add(bad), std::invalid_argument);
  bad = good, bad.camera.k[0] = 0;
  CHECK_THROWS_AS(trainer.add(bad), std::invalid_argument);
  bad = good, bad.depth.width = 80;
  CHECK_THROWS_AS(trainer.add(bad), std::invalid_argument);
  CHECK_EQ(std::size_t{0}, trainer.add(good));
}
