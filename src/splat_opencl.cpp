// 스플랫 그리기와 기울기, OpenCL GPU. splat_render.hpp 의 Renderer 와 같은 차례다: 하나를 고치면 둘 다 (식은 splat_math.inl 한 벌).
//   실수 atomic 이 없는 장치가 많아 atomic 을 안 쓴다: 네모 하나를 일꾼 16 (한 줄에 하나) 이 맡아 네모의 목록 칸마다 기울기를 적고, 스플랫이 자기 칸들을 더한다. 차례가 정해져 있어 결과도 늘 같다
#ifdef SRF_ENGINE_HAS_OPENCL
#include "srf_engine/compute/opencl_device.hpp"  // CL 헤더 (OpenCL 1.2)

#include <stdexcept>
#include <utility>

#include "splat_backend.hpp"

namespace srf_point_cloud_reconstruction::splat {
namespace {

#define SPLAT_MATH(...) #__VA_ARGS__
const char* kMath =
#include "splat_math.inl"
    ;
#undef SPLAT_MATH

const char* kKernels = R"CL(
#define TILE 16
#define FLAT 10
#define PUSH 10
#define CHANNELS 5
#define FIXED 14
#define MOST 59
#define CUT 3.0f
#define OPAQUE 1e-4f
#define WINDOW 5
#define COVERED 0.5f
#define BATCH 8

void take(__global const float* from, int count, float* to) { for (int i = 0; i < count; ++i) to[i] = from[i]; }

/* 스플랫 하나의 값. 늘 끝까지 채운다: 길이가 변하는 고리로 채우면 NVIDIA 컴파일러 (580) 가 기울기를 틀리게 만든다 (splat_gpu_matches_cpu 가 잡는다) */
void read(__global const float* from, int columns, float* v) { for (int k = 0; k < MOST; ++k) v[k] = k < columns ? from[k] : 0; }

/* 네모 번호의 양 끝을 한 수로. 비면 x0 = 1, x1 = 0 */
uint tile_range(float center, float reach, int size) {
  const float low = ceil(center - reach), high = floor(center + reach);
  if (!(high >= 0) || !(low <= size - 1) || !(low <= high)) return 1u;
  return (uint)(max(low, 0.0f) / TILE) | (uint)(min(high, (float)(size - 1)) / TILE) << 16;
}

__kernel void project(__global const float* values, const int full, const int degree, __constant float* cam, const int width, const int height, __global float* flats, __global uint* bounds) {
  const size_t i = get_global_id(0);
  const int columns = FIXED + 3 * ((full + 1) * (full + 1) - 1);
  float v[MOST], camera[22], flat[FLAT], reach[2];
  for (int k = 0; k < 22; ++k) camera[k] = cam[k];
  read(values + i * columns, columns, v);
  bounds[i * 3] = 1u; bounds[i * 3 + 1] = 0u; bounds[i * 3 + 2] = 0u;
  if (!splat_project(v, camera, CUT, flat, reach)) return;
  const uint x = tile_range(flat[0], reach[0], width), y = tile_range(flat[1], reach[1], height);
  if ((x & 0xffff) > x >> 16 || (y & 0xffff) > y >> 16) return;
  splat_color(v, camera, full, degree, flat + 7);
  for (int k = 0; k < FLAT; ++k) flats[i * FLAT + k] = flat[k];
  bounds[i * 3] = x; bounds[i * 3 + 1] = y; bounds[i * 3 + 2] = as_uint(flat[5]);
}

__kernel __attribute__((reqd_work_group_size(TILE, 1, 1)))
void shade(__global const float* flats, __global const uint* begin, __global const uint* entries, const int across, const int width, const int height, __global float* picture) {
  const int tile = get_group_id(0), x0 = tile % across * TILE, y = tile / across * TILE + (int)get_local_id(0);
  if (y >= height) return;
  const int n = min(TILE, width - x0);
  float t[TILE], sum[TILE * CHANNELS], flat[FLAT], e[2];
  for (int x = 0; x < TILE; ++x) t[x] = 1;
  for (int k = 0; k < TILE * CHANNELS; ++k) sum[k] = 0;
  int open = 1;
  for (uint at = begin[tile]; at < begin[tile + 1] && open; ++at) {
    take(flats + (size_t)entries[at] * FLAT, FLAT, flat);
    open = 0;
    for (int x = 0; x < n; ++x) {
      if (!(t[x] > OPAQUE)) continue;
      open = 1;
      const float alpha = splat_alpha(flat, x0 + x, y, CUT * CUT, e), share = alpha * t[x];
      if (alpha <= 0) continue;
      for (int c = 0; c < 3; ++c) sum[x * CHANNELS + c] += share * flat[7 + c];
      sum[x * CHANNELS + 3] += share * flat[5];
      sum[x * CHANNELS + 4] += share;
      t[x] *= 1 - alpha;
    }
  }
  for (int k = 0; k < n * CHANNELS; ++k) picture[((size_t)y * width + x0) * CHANNELS + k] = sum[k];
}

__kernel __attribute__((reqd_work_group_size(TILE, 1, 1)))
void push_back(__global const float* flats, __global const uint* begin, __global const uint* entries, const int across, const int width, const int height,
               __global const float* picture, __global const float* slope, __global float* pushes, __local float* part, __local int* open) {
  const int tile = get_group_id(0), row = get_local_id(0), x0 = tile % across * TILE, y = tile / across * TILE + row;
  const int n = y < height ? min(TILE, width - x0) : 0;
  const uint first = begin[tile], last = begin[tile + 1];
  float t[TILE], left[TILE], g[TILE * CHANNELS], flat[FLAT], e[2], push[PUSH];
  for (int x = 0; x < n; ++x) {
    const size_t pixel = ((size_t)y * width + x0 + x) * CHANNELS;
    t[x] = 1; left[x] = 0;
    for (int c = 0; c < CHANNELS; ++c) { g[x * CHANNELS + c] = slope[pixel + c]; left[x] += g[x * CHANNELS + c] * picture[pixel + c]; }
  }
  int going = 1;
  for (uint at = first; at < last; at += BATCH) {
    const int many = min((uint)BATCH, last - at);
    int any = 0;
    for (int b = 0; b < many; ++b) {
      for (int k = 0; k < PUSH; ++k) push[k] = 0;
      if (going) {
        take(flats + (size_t)entries[at + b] * FLAT, FLAT, flat);
        for (int x = 0; x < n; ++x) {
          if (!(t[x] > OPAQUE)) continue;
          any = 1;
          const float alpha = splat_alpha(flat, x0 + x, y, CUT * CUT, e);
          if (alpha <= 0) continue;
          const float* s = g + x * CHANNELS;
          left[x] -= alpha * t[x] * (s[0] * flat[7] + s[1] * flat[8] + s[2] * flat[9] + s[3] * flat[5] + s[4]);
          splat_push(flat, e, alpha, t[x], s, left[x], push);
          t[x] *= 1 - alpha;
        }
      }
      for (int k = 0; k < PUSH; ++k) part[(b * PUSH + k) * TILE + row] = push[k];
    }
    open[row] = any;
    barrier(CLK_LOCAL_MEM_FENCE);
    going = 0;
    for (int r = 0; r < TILE; ++r) going |= open[r];
    for (int k = row; k < many * PUSH; k += TILE) {
      float sum = 0;
      for (int r = 0; r < TILE; ++r) sum += part[k * TILE + r];
      pushes[(size_t)at * PUSH + k] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

__kernel void chain(__global const float* values, const int full, const int degree, __constant float* cam, const int width, const int height,
                    __global const uint* owned, __global const uint* where, __global const float* pushes, __global float* gradient, __global float* moved) {
  const size_t i = get_global_id(0);
  const int columns = FIXED + 3 * ((full + 1) * (full + 1) - 1);
  if (owned[i] == owned[i + 1]) { for (int k = 0; k < columns; ++k) gradient[i * columns + k] = 0; return; }
  float v[MOST], out[MOST], camera[22], push[PUSH];
  for (int k = 0; k < 22; ++k) camera[k] = cam[k];
  for (int k = 0; k < PUSH; ++k) push[k] = 0;
  read(values + i * columns, columns, v);
  for (uint at = owned[i]; at < owned[i + 1]; ++at)
    for (int k = 0; k < PUSH; ++k) push[k] += pushes[(size_t)where[at] * PUSH + k];
  splat_chain(v, camera, full, degree, push, out);
  for (int k = 0; k < columns; ++k) gradient[i * columns + k] = out[k];
  moved[i * 2] += hypot(push[0] * width / 2, push[1] * height / 2);
  moved[i * 2 + 1] += 1;
}

__kernel void adjust(__global float* values, __global float* first, __global float* second, __global const float* gradient, __constant float* rates, const int columns, const float fix1, const float fix2) {
  const size_t i = get_global_id(0);
  const float g = gradient[i];
  first[i] = 0.9f * first[i] + (1 - 0.9f) * g;
  second[i] = 0.999f * second[i] + (1 - 0.999f) * g * g;
  values[i] -= rates[i % columns] * (first[i] / fix1) / (sqrt(second[i] / fix2) + 1e-15f);
}

/* 색마다 다섯 장: x · y · x² · y² · xy (x = 밝기를 맞춘 그림, y = 사진) */
__kernel void windows(__global const float* picture, __global const uchar* rgb, __constant float* gain, const int pixels, __global float* planes) {
  const int i = get_global_id(0), c = get_global_id(1);
  const float x = gain[c] * picture[(size_t)i * CHANNELS + c], y = rgb[(size_t)i * 3 + c] / 255.0f;
  __global float* p = planes + (size_t)c * 5 * pixels + i;
  p[0] = x; p[pixels] = y; p[2 * (size_t)pixels] = x * x; p[3 * (size_t)pixels] = y * y; p[4 * (size_t)pixels] = x * y;
}

/* step 1 = 가로, width = 세로. 밖은 0 */
__kernel void blur(__global const float* from, __global float* to, __constant float* g, const int width, const int height, const int down) {
  const int x = get_global_id(0), y = get_global_id(1), at = down ? y : x, size = down ? height : width, step = down ? width : 1;
  const size_t here = ((size_t)get_global_id(2) * height + y) * width + x;
  float sum = 0;
  for (int k = max(-WINDOW, -at); k <= min(WINDOW, size - 1 - at); ++k) sum += g[k + WINDOW] * from[(long)here + k * step];
  to[here] = sum;
}

__kernel void similar(__global float* planes, const int width, const int pixels, __global float* rows) {
  const int y = get_global_id(0), c = get_global_id(1);
  float same = 0, d[3];
  for (int x = 0; x < width; ++x) {
    __global float* p = planes + (size_t)c * 5 * pixels + (size_t)y * width + x;
    same += splat_ssim(p[0], p[pixels], p[2 * (size_t)pixels], p[3 * (size_t)pixels], p[4 * (size_t)pixels], d);
    p[0] = d[0]; p[2 * (size_t)pixels] = d[1]; p[4 * (size_t)pixels] = d[2];
  }
  rows[(y * 3 + c) * 4] = same;
}

/* 화소 칸마다의 기울기. rows: 줄 · 색마다 SSIM 합 · L1 합 · 배율 기울기 · 깊이 손실 */
__kernel void slopes(__global const float* picture, __global const uchar* rgb, __global const ushort* depth, const int has_depth, __constant float* gain, __global const float* planes,
                     const int width, const int pixels, const float ssim_weight, const float depth_weight, __global float* slope, __global float* rows) {
  const int row = get_global_id(0), c = get_global_id(1);
  float off = 0, pull = 0, far = 0;
  const float scale = 1.0f / (pixels * 3.0f);
  for (int column = 0; column < width; ++column) {
    const size_t i = (size_t)row * width + column;
    __global const float* p = planes + (size_t)c * 5 * pixels + i;
    const float x = gain[c] * picture[i * CHANNELS + c], y = rgb[i * 3 + c] / 255.0f;
    off += fabs(x - y);
    const float g = scale * ((1 - ssim_weight) * ((x > y) - (x < y)) - ssim_weight * (p[0] + 2 * x * p[2 * (size_t)pixels] + y * p[4 * (size_t)pixels]));
    slope[i * CHANNELS + c] = g * gain[c];
    pull += g * x;
    if (c != 0) continue;
    slope[i * CHANNELS + 3] = 0; slope[i * CHANNELS + 4] = 0;
    const float z = has_depth ? depth[i] * 0.001f : 0, sum = picture[i * CHANNELS + 3], cover = picture[i * CHANNELS + 4];
    if (z <= 0 || cover < COVERED) continue;
    const float mean = sum / cover, weight = depth_weight / (pixels * max(z, 1.0f) * max(z, 1.0f)), h = weight * ((mean > z) - (mean < z));
    far += weight * fabs(mean - z);
    slope[i * CHANNELS + 3] = h / cover;
    slope[i * CHANNELS + 4] = -h * mean / cover;
  }
  rows[(row * 3 + c) * 4 + 1] = off; rows[(row * 3 + c) * 4 + 2] = pull; rows[(row * 3 + c) * 4 + 3] = far;
}
)CL";

void check(cl_int status, const char* what) {
  if (status != CL_SUCCESS) throw std::runtime_error(std::string("splat ") + what + " (OpenCL " + std::to_string(status) + ")");
}

struct Buffer {  // 모자라면 늘린다 (있던 값은 버린다)
  cl_mem memory = nullptr;
  std::size_t bytes = 0;
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : memory(std::exchange(other.memory, nullptr)), bytes(std::exchange(other.bytes, 0)) {}
  Buffer& operator=(Buffer&& other) noexcept {
    std::swap(memory, other.memory), std::swap(bytes, other.bytes);
    return *this;
  }
  ~Buffer() {
    if (memory != nullptr) clReleaseMemObject(memory);
  }
  void fit(cl_context context, std::size_t need) {
    if (need <= bytes) return;
    if (memory != nullptr) clReleaseMemObject(memory);
    memory = nullptr, bytes = 0;
    cl_int status = CL_SUCCESS;
    const std::size_t size = need + need / 4;
    memory = clCreateBuffer(context, CL_MEM_READ_WRITE, size, nullptr, &status);
    check(status, "clCreateBuffer");
    bytes = size;
  }
};

class OpenClBackend final : public SplatBackend {
 public:
  OpenClBackend(cl_device_id device, std::string name) : name_(std::move(name)) {
    cl_int status = CL_SUCCESS;
    context_.reset(clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status));
    check(status, "clCreateContext");
    queue_.reset(clCreateCommandQueue(context_.get(), device, 0, &status));
    check(status, "clCreateCommandQueue");
    const char* sources[] = {"#define real float\n#define FN\n", kMath, kKernels};
    program_.reset(clCreateProgramWithSource(context_.get(), 3, sources, nullptr, &status));
    check(status, "clCreateProgramWithSource");
    if (clBuildProgram(program_.get(), 1, &device, "-cl-single-precision-constant", nullptr, nullptr) != CL_SUCCESS) {
      std::size_t size = 0;
      clGetProgramBuildInfo(program_.get(), device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
      std::string log(size, '\0');
      clGetProgramBuildInfo(program_.get(), device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
      throw std::runtime_error("splat 커널 빌드 실패: " + log);
    }
    for (auto [kernel, kernel_name] : {std::pair{&project_, "project"}, std::pair{&shade_, "shade"}, std::pair{&push_back_, "push_back"}, std::pair{&chain_, "chain"}, std::pair{&adjust_, "adjust"},
                                       std::pair{&windows_, "windows"}, std::pair{&blur_, "blur"}, std::pair{&similar_, "similar"}, std::pair{&slopes_, "slopes"}}) {
      kernel->reset(clCreateKernel(program_.get(), kernel_name, &status));
      check(status, kernel_name);
    }
    std::array<float, 2 * kWindow + 1> g{};
    float sum = 0;
    for (int k = -kWindow; k <= kWindow; ++k) sum += g[k + kWindow] = std::exp(static_cast<float>(-k * k) / 4.5F);
    for (float& v : g) v /= sum;
    write(window_, g.data(), sizeof(g));
  }

  [[nodiscard]] std::string name() const override { return name_; }

  void add(const Photo& photo) override {
    photos_.emplace_back();
    write(photos_.back().rgb, photo.rgb.data(), photo.rgb.size());
    photos_.back().depths = photo.depth.size();
    if (!photo.depth.empty()) write(photos_.back().depth, photo.depth.data(), photo.depth.size() * sizeof(std::uint16_t));
  }

  void remove(std::size_t photo) override { photos_.erase(photos_.begin() + static_cast<std::ptrdiff_t>(photo)); }

  void load(const Values& values) override {
    degree_ = values.degree, count_ = values.size();
    const std::size_t bytes = values.values.size() * sizeof(float);
    write(values_, values.values.data(), bytes);
    write(first_, values.first.data(), bytes);
    write(second_, values.second.data(), bytes);
    const std::vector<float> none(count_ * 2, 0.0F);
    write(moved_, none.data(), none.size() * sizeof(float));
    gradient_.fit(context_.get(), bytes);
    flats_.fit(context_.get(), count_ * kFlat * sizeof(float));
    bounds_.fit(context_.get(), count_ * sizeof(Bounds));
  }

  void save(Values& values) const override {
    values.degree = degree_;
    for (auto [to, from] : {std::pair{&values.values, &values_}, std::pair{&values.first, &first_}, std::pair{&values.second, &second_}}) {
      to->resize(count_ * static_cast<std::size_t>(columns_of(degree_)));
      read(*from, to->data(), to->size() * sizeof(float));
    }
  }
  void moved(std::vector<float>& sums) const override { sums.resize(count_ * 2), read(moved_, sums.data(), sums.size() * sizeof(float)); }
  void gradient(std::vector<float>& out) const override { out.resize(count_ * static_cast<std::size_t>(columns_of(degree_))), read(gradient_, out.data(), out.size() * sizeof(float)); }

  void depth(std::size_t photo, std::vector<std::uint16_t>& mm) const override {
    mm.resize(photos_.at(photo).depths);
    read(photos_[photo].depth, mm.data(), mm.size() * sizeof(std::uint16_t));
  }

  void draw(const Camera<float>& camera, int degree, std::vector<float>& picture) override {
    shade(camera, degree);
    picture.resize(static_cast<std::size_t>(camera.width) * camera.height * kChannels);
    read(picture_, picture.data(), picture.size() * sizeof(float));
  }

  double learn(std::size_t photo, const Camera<float>& camera, int degree, const std::array<float, 3>& gain, const Weights& weights, std::array<float, 3>& gain_gradient) override {
    const PhotoBuffers& target = photos_.at(photo);
    shade(camera, degree);
    const std::size_t width = static_cast<std::size_t>(camera.width), height = static_cast<std::size_t>(camera.height), pixels = width * height;
    const int across = static_cast<int>(width), down = static_cast<int>(height), size = static_cast<int>(pixels);
    cl_context context = context_.get();
    planes_.fit(context, pixels * 15 * sizeof(float)), swap_.fit(context, pixels * 15 * sizeof(float));
    slope_.fit(context, pixels * kChannels * sizeof(float)), rows_.fit(context, height * 12 * sizeof(float));
    pushes_.fit(context, std::max<std::size_t>(tiles_.entries.size(), 1) * kPush * sizeof(float));
    write(gain_, gain.data(), sizeof(gain));
    run(windows_, {pixels, 3}, {}, picture_, target.rgb, gain_, size, planes_);
    const auto blur = [&] {
      run(blur_, {width, height, 15}, {}, planes_, swap_, window_, across, down, 0);
      run(blur_, {width, height, 15}, {}, swap_, planes_, window_, across, down, 1);
    };
    blur();
    run(similar_, {height, 3}, {}, planes_, across, size, rows_);
    blur();
    const bool has_depth = target.depth.memory != nullptr && weights.depth > 0;
    run(slopes_, {height, 3}, {}, picture_, target.rgb, has_depth ? target.depth : target.rgb, static_cast<int>(has_depth), gain_, planes_, across, size, static_cast<float>(weights.ssim), static_cast<float>(weights.depth), slope_, rows_);
    const std::size_t tiles = tiles_.begin.size() - 1;
    run(push_back_, {tiles * kTile}, {kTile}, flats_, begin_, entries_, tiles_.across, across, down, picture_, slope_, pushes_, Local{8 * kPush * kTile * sizeof(float)}, Local{kTile * sizeof(int)});
    run(chain_, {count_}, {}, values_, degree_, degree, camera_, across, down, owned_, where_, pushes_, gradient_, moved_);
    std::vector<float> rows(height * 12);
    read(rows_, rows.data(), rows.size() * sizeof(float));
    double loss = 0;
    std::array<double, 3> pull{};
    for (std::size_t i = 0; i < rows.size(); i += 4) {
      loss += (weights.ssim * (static_cast<double>(width) - rows[i]) + (1 - weights.ssim) * rows[i + 1]) / static_cast<double>(pixels * 3) + rows[i + 3];
      pull[i / 4 % 3] += rows[i + 2];
    }
    for (std::size_t c = 0; c < 3; ++c) gain_gradient[c] = static_cast<float>(pull[c]);
    return loss;
  }

  void adjust(const std::vector<float>& rates, int count) override {
    write(rates_, rates.data(), rates.size() * sizeof(float));
    run(adjust_, {count_ * rates.size()}, {}, values_, first_, second_, gradient_, rates_, static_cast<int>(rates.size()), 1 - std::pow(kBeta1, static_cast<float>(count)), 1 - std::pow(kBeta2, static_cast<float>(count)));
  }

 private:
  struct PhotoBuffers {
    Buffer rgb, depth;
    std::size_t depths = 0;  // 깊이 화소 수
  };
  struct Local { std::size_t bytes; };
  template <auto Release>
  struct Closer {
    template <class T>
    void operator()(T* p) const { Release(p); }
  };
  template <class T, auto Release>
  using Handle = std::unique_ptr<std::remove_pointer_t<T>, Closer<Release>>;

  void write(Buffer& buffer, const void* data, std::size_t bytes) {
    buffer.fit(context_.get(), std::max<std::size_t>(bytes, 4));
    if (bytes != 0) check(clEnqueueWriteBuffer(queue_.get(), buffer.memory, CL_TRUE, 0, bytes, data, 0, nullptr, nullptr), "write");
  }
  void read(const Buffer& buffer, void* data, std::size_t bytes) const {
    if (bytes != 0) check(clEnqueueReadBuffer(queue_.get(), buffer.memory, CL_TRUE, 0, bytes, data, 0, nullptr, nullptr), "read");
  }
  static void argument(cl_kernel kernel, cl_uint at, const Buffer& value) { check(clSetKernelArg(kernel, at, sizeof(cl_mem), &value.memory), "clSetKernelArg"); }
  static void argument(cl_kernel kernel, cl_uint at, Local value) { check(clSetKernelArg(kernel, at, value.bytes, nullptr), "clSetKernelArg"); }
  static void argument(cl_kernel kernel, cl_uint at, int value) { check(clSetKernelArg(kernel, at, sizeof(value), &value), "clSetKernelArg"); }
  static void argument(cl_kernel kernel, cl_uint at, float value) { check(clSetKernelArg(kernel, at, sizeof(value), &value), "clSetKernelArg"); }
  using Kernel = Handle<cl_kernel, clReleaseKernel>;
  template <class... Arguments>
  void run(const Kernel& kernel, std::vector<std::size_t> global, std::vector<std::size_t> local, const Arguments&... arguments) {
    cl_uint at = 0;
    (argument(kernel.get(), at++, arguments), ...);
    check(clEnqueueNDRangeKernel(queue_.get(), kernel.get(), static_cast<cl_uint>(global.size()), nullptr, global.data(), local.empty() ? nullptr : local.data(), 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
  }

  void shade(const Camera<float>& camera, int degree) {
    write(camera_, camera.values.data(), sizeof(camera.values));
    run(project_, {count_}, {}, values_, degree_, degree, camera_, camera.width, camera.height, flats_, bounds_);
    // shortcut: 깊이 정렬과 네모에 담기는 CPU 가 한다 (스플랫 30 만 개에 약 10 ms). 이것이 한 걸음의 대부분이 되면 GPU 정렬로
    seen_.resize(count_);
    read(bounds_, seen_.data(), count_ * sizeof(Bounds));
    tiles_.arrange(seen_, camera.width, camera.height);
    for (auto [buffer, list] : {std::pair{&begin_, &tiles_.begin}, std::pair{&entries_, &tiles_.entries}, std::pair{&owned_, &tiles_.owned}, std::pair{&where_, &tiles_.where}}) write(*buffer, list->data(), list->size() * sizeof(std::uint32_t));
    picture_.fit(context_.get(), static_cast<std::size_t>(camera.width) * camera.height * kChannels * sizeof(float));
    run(shade_, {(tiles_.begin.size() - 1) * kTile}, {kTile}, flats_, begin_, entries_, tiles_.across, camera.width, camera.height, picture_);
  }

  std::string name_;
  Handle<cl_context, clReleaseContext> context_;
  Handle<cl_command_queue, clReleaseCommandQueue> queue_;
  Handle<cl_program, clReleaseProgram> program_;
  Kernel project_, shade_, push_back_, chain_, adjust_, windows_, blur_, similar_, slopes_;
  Buffer values_, first_, second_, gradient_, moved_, flats_, bounds_, begin_, entries_, owned_, where_, picture_, slope_, pushes_, planes_, swap_, rows_, gain_, rates_, camera_, window_;
  std::vector<PhotoBuffers> photos_;
  std::vector<Bounds> seen_;
  Tiles tiles_;
  int degree_ = 0;
  std::size_t count_ = 0;
};

}  // namespace

std::unique_ptr<SplatBackend> make_opencl_backend(const std::string& want, std::string& log) {
  for (const auto& device : srf_engine::compute::opencl_devices(want, log)) {  // 고르는 순서는 srf_engine (cuda → gpu → mps)
    try {
      return std::make_unique<OpenClBackend>(device.device, device.kind + ": " + device.name);
    } catch (const std::exception& error) {
      log += device.kind + " (" + device.name + "): " + error.what() + " · ";
    }
  }
  return nullptr;
}

}  // namespace srf_point_cloud_reconstruction::splat
#endif
