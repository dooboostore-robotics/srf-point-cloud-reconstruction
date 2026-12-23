// TSDF 칸 계산 — OpenCL GPU. 장치 이름은 시뮬레이터 카메라 렌더 (render/gpu_renderer.hpp) 와 같은 규칙:
//   cuda = NVIDIA GPU (CUDA API 를 쓰는 것이 아니라 NVIDIA 장치를 고른다는 뜻) · gpu = 다른 GPU (AMD · Intel) · mps = Apple GPU
//   커널 integrate_voxel 은 tsdf_cpu.cpp 의 update_voxel 과 같은 식이다: 하나를 고치면 둘 다.
// srf_engine 이 OpenCL 을 찾았을 때만 (SRF_ENGINE_HAS_OPENCL) 컴파일된다
#ifdef SRF_ENGINE_HAS_OPENCL
#include "srf_engine/compute/opencl_device.hpp"  // CL 헤더 (OpenCL 1.2)

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "tsdf_backend.hpp"

namespace srf_point_cloud_reconstruction::tsdf {
namespace {

const char* kKernels = R"CL(
#define BLOCK 8
#define BV 512
#define VF 9
#define SEEN_THROUGH 0.6f
#define SHOW_SAMPLES 2.0f
#define APPEARANCE_WEIGHT 5.0f

// p: camera_from_map 3x4 (0..11), u0, v0, step, voxel_size (12..15), clear_only (16), occluded_clear (17)
__kernel void integrate_voxel(__global float* vox, __global const int* slots, __global const int* blocks,
                              __global const float* nearest, __global const float* point, __global const float* color,
                              __global const float* p, const int cols, const int rows, const float trunc, const float maxw,
                              const float noise, __global const float* trusts) {
  const int gid = get_global_id(0);
  const int i = gid / BV, k = gid % BV;
  const float size = p[15];
  const float cx = ((float)(blocks[3 * i] * BLOCK + k % BLOCK) + 0.5f) * size;
  const float cy = ((float)(blocks[3 * i + 1] * BLOCK + (k / BLOCK) % BLOCK) + 0.5f) * size;
  const float cz = ((float)(blocks[3 * i + 2] * BLOCK + k / (BLOCK * BLOCK)) + 0.5f) * size;
  __global float* v = vox + ((size_t)slots[i] * BV + (size_t)k) * VF;
  const float qx = p[0] * cx + p[1] * cy + p[2] * cz + p[3];
  const float qy = p[4] * cx + p[5] * cy + p[6] * cz + p[7];
  const float qz = p[8] * cx + p[9] * cy + p[10] * cz + p[11];
  if (qz <= 0.05f) return;
  const int col = (int)floor((qx / qz - p[12]) / p[14]);
  const int row = (int)floor((qy / qz - p[13]) / p[14]);
  if (col < 0 || row < 0 || col >= cols || row >= rows) return;
  const float distance = sqrt(qx * qx + qy * qy + qz * qz);
  float measured = INFINITY, best2 = INFINITY, farthest = 0.0f;
  int own = 0, count = 0;
  for (int r = max(0, row - 1); r <= min(rows - 1, row + 1); ++r)
    for (int c = max(0, col - 1); c <= min(cols - 1, col + 1); ++c) {
      const int at = r * cols + c;
      const float range = nearest[at];
      if (isinf(range)) continue;
      ++count;
      measured = fmin(measured, range);
      farthest = fmax(farthest, range);
      const float dx = point[at * 3] - cx, dy = point[at * 3 + 1] - cy, dz = point[at * 3 + 2] - cz;
      if (dx * dx + dy * dy + dz * dz < best2) { best2 = dx * dx + dy * dy + dz * dz; own = at; }
    }
  if (count < (p[16] > 0.5f ? 1 : 5)) return;  // 비우기만 (라이다): 줄 사이 빈 칸도 이웃 줄의 가장 가까운 측정까지는 비었다
  const float sigma = noise * measured * measured;
  const bool close = p[16] < 0.5f && best2 < trunc * trunc;  // 가장 가까운 측정점까지로도 표면 근처 (cpu 와 같다)
  if (p[17] > 0.0f && p[16] < 0.5f && count == 9 && !close) {  // 다시 본 화각: 이웃 9 개 표면 모두보다 확실히 뒤 (p[17] 안) — 갇힌 옛 표면을 지운다 (cpu 와 같다)
    const float behind = distance - farthest;
    if (behind > trunc + 3.0f * sigma && behind <= p[17]) {
      for (int j = 0; j < VF; ++j) v[j] = 0.0f;
      return;
    }
  }
  const float gap = measured - distance;
  if (gap < -trunc && !close) return;
  if (p[16] > 0.5f && gap <= trunc + 3.0f * sigma) return;  // 비우기만 하는 장 (p[16] = clear_only)
  const float weight = v[1];
  float observation = trunc;
  float euclid = INFINITY, trust = 1.0f;
  if (close || gap <= trunc + 3.0f * sigma) {
    euclid = sqrt(best2), trust = trusts[own];
    observation = clamp(distance < nearest[own] ? euclid : -euclid, -trunc, trunc);
  } else if (weight <= 0.0f) {
    return;
  }
  v[0] = (v[0] * weight + observation * trust) / (weight + trust);
  v[1] = fmin(weight + trust, maxw);
  if (euclid < fmax(0.75f * size, sigma)) {
    const float s = v[8];
    const float share = s <= 0.0f ? 1.0f : trust / fmin(v[1], APPEARANCE_WEIGHT + 1.0f), color_share = v[5] < 0.0f ? 1.0f : share;  // 색을 모르던 칸 (음수) 은 처음 온 색이 그대로 된다 (cpu 와 같다)
    for (int j = 0; j < 3; ++j) {
      v[2 + j] += share * (point[own * 3 + j] - v[2 + j]);
      if (color[own * 3] >= 0.0f) v[5 + j] += color_share * (color[own * 3 + j] - v[5 + j]);
      else if (s <= 0.0f) v[5 + j] = -1.0f;
    }
    v[8] = fmin(s + 1.0f, fmin(maxw, APPEARANCE_WEIGHT));
  } else if (observation > fmax(1.5f * size, 3.0f * sigma)) {
    v[8] *= SEEN_THROUGH;
  }
  if (v[0] >= 0.9f * trunc && v[8] < SHOW_SAMPLES)
    for (int j = 0; j < VF; ++j) v[j] = 0.0f;
}

__kernel void block_empty(__global const float* vox, __global const int* slots, __global uchar* empty) {
  const int i = get_global_id(0);
  __global const float* b = vox + (size_t)slots[i] * BV * VF;
  uchar none = 1;
  for (int k = 0; k < BV; ++k) if (b[k * VF + 1] > 0.0f) { none = 0; break; }
  empty[i] = none;
}

__kernel void reset_slots(__global float* vox, __global const int* slots) {
  const int gid = get_global_id(0);
  __global float* v = vox + ((size_t)slots[gid / BV] * BV + (size_t)(gid % BV)) * VF;
  for (int j = 0; j < VF; ++j) v[j] = 0.0f;
}

__kernel void decay_voxels(__global float* vox, const float factor) {
  __global float* v = vox + (size_t)get_global_id(0) * VF;
  v[1] *= factor;
  v[8] *= factor;
  if (v[1] < 0.5f) for (int j = 0; j < VF; ++j) v[j] = 0.0f;
}

__kernel void surface_voxels(__global const float* vox, __global const int* slots, const float min_weight, const float band,
                             __global float* out, __global int* count, const int capacity) {
  const int gid = get_global_id(0);
  __global const float* v = vox + ((size_t)slots[gid / BV] * BV + (size_t)(gid % BV)) * VF;
  if (v[1] < min_weight || v[8] < SHOW_SAMPLES || fabs(v[0]) >= band) return;
  const int at = atomic_inc(count);
  if (at >= capacity) return;
  for (int j = 0; j < 6; ++j) out[at * 6 + j] = v[2 + j];
}
)CL";

void check(cl_int status, const char* what) {
  if (status != CL_SUCCESS) throw std::runtime_error(std::string(what) + " (OpenCL " + std::to_string(status) + ")");
}

class OpenClBackend final : public TsdfBackend {
 public:
  OpenClBackend(cl_device_id device, std::string name) : device_(device), name_(std::move(name)) {
    cl_int status = CL_SUCCESS;
    context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &status);
    check(status, "clCreateContext");
    queue_ = clCreateCommandQueue(context_, device_, 0, &status);
    check(status, "clCreateCommandQueue");
    program_ = clCreateProgramWithSource(context_, 1, &kKernels, nullptr, &status);
    check(status, "clCreateProgramWithSource");
    if (clBuildProgram(program_, 1, &device_, "", nullptr, nullptr) != CL_SUCCESS) {
      std::size_t size = 0;
      clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
      std::string log(size, '\0');
      clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
      throw std::runtime_error("커널 빌드 실패: " + log);
    }
    for (auto [kernel, kernel_name] : {std::pair{&integrate_, "integrate_voxel"}, std::pair{&empty_, "block_empty"}, std::pair{&reset_, "reset_slots"},
                                       std::pair{&decay_, "decay_voxels"}, std::pair{&surface_, "surface_voxels"}}) {
      *kernel = clCreateKernel(program_, kernel_name, &status);
      check(status, kernel_name);
    }
  }

  ~OpenClBackend() override {
    for (cl_mem buffer : {voxels_, out_}) if (buffer != nullptr) clReleaseMemObject(buffer);
    for (cl_kernel kernel : {integrate_, empty_, reset_, decay_, surface_}) if (kernel != nullptr) clReleaseKernel(kernel);
    if (program_ != nullptr) clReleaseProgram(program_);
    if (queue_ != nullptr) clReleaseCommandQueue(queue_);
    if (context_ != nullptr) clReleaseContext(context_);
  }

  [[nodiscard]] std::string name() const override { return name_; }

  void resize(int slots) override {
    const std::size_t bytes = static_cast<std::size_t>(slots) * kBlockVoxels * kVoxelFloats * sizeof(float);
    if (bytes <= voxel_bytes_) return;
    cl_int status = CL_SUCCESS;
    cl_mem bigger = clCreateBuffer(context_, CL_MEM_READ_WRITE, bytes, nullptr, &status);
    check(status, "clCreateBuffer voxels");
    if (voxels_ != nullptr) {
      status = clEnqueueCopyBuffer(queue_, voxels_, bigger, 0, 0, voxel_bytes_, 0, nullptr, nullptr);  // NVIDIA 는 처음 쓸 때 잡는다: 모자라면 여기서 안다
      if (status == CL_SUCCESS) status = clFinish(queue_);
      if (status != CL_SUCCESS) clReleaseMemObject(bigger);  // 옛 것은 그대로 두어 읽어 갈 수 있게
      check(status, "copy voxels");
      clReleaseMemObject(voxels_);
    }
    voxels_ = bigger;
    voxel_bytes_ = bytes;
  }

  void reset(const std::vector<int>& slots) override {
    if (slots.empty()) return;
    Buffer list(context_, slots);
    set(reset_, 0, voxels_), set(reset_, 1, list.mem);
    run(reset_, slots.size() * kBlockVoxels);
  }

  void integrate(const TsdfFrame& frame, const std::vector<int>& slots, const std::vector<std::array<int, 3>>& blocks,
                 std::vector<std::uint8_t>& empty) override {
    empty.assign(slots.size(), 0);
    if (slots.empty()) return;
    std::vector<int> flat;
    flat.reserve(blocks.size() * 3);
    for (const auto& b : blocks) flat.insert(flat.end(), b.begin(), b.end());
    std::vector<float> params(frame.camera_from_map, frame.camera_from_map + 12);
    params.insert(params.end(), {frame.u0, frame.v0, frame.step, frame.voxel_size, frame.clear_only ? 1.0F : 0.0F, frame.occluded_clear});
    Buffer list(context_, slots), indices(context_, flat), nearest(context_, frame.nearest), point(context_, frame.point),
        color(context_, frame.color), p(context_, params), weight(context_, frame.weight);
    set(integrate_, 0, voxels_), set(integrate_, 1, list.mem), set(integrate_, 2, indices.mem), set(integrate_, 3, nearest.mem),
        set(integrate_, 4, point.mem), set(integrate_, 5, color.mem), set(integrate_, 6, p.mem);
    check(clSetKernelArg(integrate_, 7, sizeof(int), &frame.cols), "arg cols");
    check(clSetKernelArg(integrate_, 8, sizeof(int), &frame.rows), "arg rows");
    check(clSetKernelArg(integrate_, 9, sizeof(float), &frame.truncation), "arg trunc");
    check(clSetKernelArg(integrate_, 10, sizeof(float), &frame.max_weight), "arg maxw");
    check(clSetKernelArg(integrate_, 11, sizeof(float), &frame.depth_noise), "arg noise");
    set(integrate_, 12, weight.mem);
    run(integrate_, slots.size() * kBlockVoxels);
    cl_int status = CL_SUCCESS;
    cl_mem flags = clCreateBuffer(context_, CL_MEM_WRITE_ONLY, slots.size(), nullptr, &status);
    check(status, "clCreateBuffer empty");
    set(empty_, 0, voxels_), set(empty_, 1, list.mem), set(empty_, 2, flags);
    run(empty_, slots.size());
    status = clEnqueueReadBuffer(queue_, flags, CL_TRUE, 0, slots.size(), empty.data(), 0, nullptr, nullptr);
    clReleaseMemObject(flags);
    check(status, "read empty");
  }

  void decay(float factor, int slots) override {
    const std::size_t voxels = std::min(voxel_bytes_ / (kVoxelFloats * sizeof(float)), static_cast<std::size_t>(slots) * kBlockVoxels);
    if (voxels == 0) return;
    set(decay_, 0, voxels_);
    check(clSetKernelArg(decay_, 1, sizeof(float), &factor), "arg factor");
    run(decay_, voxels);
  }

  void read(const std::vector<int>& slots, std::vector<float>& out) override {
    constexpr std::size_t per = static_cast<std::size_t>(kBlockVoxels) * kVoxelFloats;
    out.resize(slots.size() * per);
    if (slots.empty()) return;
    for (std::size_t i = 0, j = 0; i < slots.size(); i = j) {  // 이어진 슬롯끼리 한 번에
      for (j = i + 1; j < slots.size() && slots[j] == slots[j - 1] + 1;) ++j;
      check(clEnqueueReadBuffer(queue_, voxels_, CL_FALSE, static_cast<std::size_t>(slots[i]) * per * sizeof(float), (j - i) * per * sizeof(float), out.data() + i * per, 0, nullptr, nullptr), "read voxels");
    }
    check(clFinish(queue_), "clFinish");
  }

  TsdfSurface surface(const std::vector<int>& slots, const std::vector<std::array<int, 3>>& blocks, float min_weight, float voxel_size) override {
    (void)blocks;
    TsdfSurface out;
    if (slots.empty()) return out;
    Buffer list(context_, slots);
    const float band = 0.75F * voxel_size;
    for (int attempt = 0; attempt < 2; ++attempt) {  // 넘치면 크기를 늘려 한 번 더
      ensure_out();
      int zero = 0;
      cl_int status = CL_SUCCESS;
      cl_mem count = clCreateBuffer(context_, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int), &zero, &status);
      check(status, "clCreateBuffer count");
      set(surface_, 0, voxels_), set(surface_, 1, list.mem);
      check(clSetKernelArg(surface_, 2, sizeof(float), &min_weight), "arg min_weight");
      check(clSetKernelArg(surface_, 3, sizeof(float), &band), "arg band");
      set(surface_, 4, out_), set(surface_, 5, count);
      check(clSetKernelArg(surface_, 6, sizeof(int), &out_capacity_), "arg capacity");
      run(surface_, slots.size() * kBlockVoxels);
      int found = 0;
      status = clEnqueueReadBuffer(queue_, count, CL_TRUE, 0, sizeof(int), &found, 0, nullptr, nullptr);
      clReleaseMemObject(count);
      check(status, "read count");
      if (found > out_capacity_) {
        out_capacity_ = found + found / 4;
        clReleaseMemObject(out_);
        out_ = nullptr;
        continue;
      }
      std::vector<float> data(static_cast<std::size_t>(found) * 6);
      if (found > 0) check(clEnqueueReadBuffer(queue_, out_, CL_TRUE, 0, data.size() * sizeof(float), data.data(), 0, nullptr, nullptr), "read surface");
      out.positions.reserve(static_cast<std::size_t>(found));
      out.colors.reserve(static_cast<std::size_t>(found));
      for (int i = 0; i < found; ++i) {
        const float* s = &data[static_cast<std::size_t>(i) * 6];
        out.positions.push_back({s[0], s[1], s[2]});
        out.colors.push_back(shown_color(s + 3));
      }
      break;
    }
    return out;
  }

 private:
  struct Buffer {  // 한 번 쓰고 버리는 입력 버퍼 (장마다 수 MB — 5 Hz 면 충분)
    template <class T>
    Buffer(cl_context context, const std::vector<T>& data) {
      cl_int status = CL_SUCCESS;
      mem = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, std::max<std::size_t>(1, data.size()) * sizeof(T),
                           data.empty() ? const_cast<T*>(&kZero<T>) : const_cast<T*>(data.data()), &status);
      check(status, "clCreateBuffer");
    }
    ~Buffer() { clReleaseMemObject(mem); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template <class T>
    static inline const T kZero{};
    cl_mem mem = nullptr;
  };

  static void set(cl_kernel kernel, cl_uint index, cl_mem buffer) { check(clSetKernelArg(kernel, index, sizeof(cl_mem), &buffer), "clSetKernelArg"); }

  void run(cl_kernel kernel, std::size_t global) {
    check(clEnqueueNDRangeKernel(queue_, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
    check(clFinish(queue_), "clFinish");
  }

  void ensure_out() {
    if (out_ != nullptr) return;
    cl_int status = CL_SUCCESS;
    out_ = clCreateBuffer(context_, CL_MEM_WRITE_ONLY, static_cast<std::size_t>(out_capacity_) * 6 * sizeof(float), nullptr, &status);
    check(status, "clCreateBuffer surface");
  }

  cl_device_id device_;
  std::string name_;
  cl_context context_ = nullptr;
  cl_command_queue queue_ = nullptr;
  cl_program program_ = nullptr;
  cl_kernel integrate_ = nullptr, empty_ = nullptr, reset_ = nullptr, decay_ = nullptr, surface_ = nullptr;
  cl_mem voxels_ = nullptr, out_ = nullptr;
  std::size_t voxel_bytes_ = 0;
  int out_capacity_ = 262144;
};

}  // namespace

std::unique_ptr<TsdfBackend> make_opencl_backend(const std::string& want, std::string& log) {
  for (const auto& device : srf_engine::compute::opencl_devices(want, log)) {  // 고르는 순서는 srf_engine (cuda → gpu → mps)
    try {
      return std::make_unique<OpenClBackend>(device.device, device.kind + ": " + device.name);
    } catch (const std::exception& error) {
      log += device.kind + " (" + device.name + ") 실패: " + error.what() + " · ";
    }
  }
  return nullptr;
}

}  // namespace srf_point_cloud_reconstruction::tsdf
#endif  // SRF_ENGINE_HAS_OPENCL
