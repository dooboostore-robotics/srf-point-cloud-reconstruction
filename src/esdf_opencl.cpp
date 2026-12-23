// ESDF 거리 — OpenCL GPU. 축마다 한 번, 칸에서 바깥으로 나가며 거리² 이 지금 값보다 작은 동안만 본다. 거리² 은 정수라 CPU (esdf.cpp) 와 답이 똑같다
#include "srf_point_cloud_reconstruction/esdf.hpp"

#include <cstdio>

#ifdef SRF_ENGINE_HAS_OPENCL
#include "srf_engine/compute/opencl_device.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace srf_point_cloud_reconstruction {
namespace {
constexpr int kFar = 1 << 29;  // 그 줄에 물체가 없다
const char* kKernel = R"CL(
__kernel void along(__global const int* in, __global int* out, const int n, const int stride) {
  const int at = get_global_id(0), i = (at / stride) % n;
  int best = in[at];
  for (int d = 1; d < n && d * d < best; ++d) {
    if (i >= d) best = min(best, in[at - d * stride] + d * d);
    if (i + d < n) best = min(best, in[at + d * stride] + d * d);
  }
  out[at] = best;
}
)CL";
void check(cl_int status, const char* what) {
  if (status != CL_SUCCESS) throw std::runtime_error(std::string(what) + " (OpenCL " + std::to_string(status) + ")");
}
}  // namespace

struct DistanceTransform::OpenCl {
  cl_context context = nullptr;
  cl_command_queue queue = nullptr;
  cl_program program = nullptr;
  cl_kernel kernel = nullptr;
  cl_mem a = nullptr, b = nullptr;
  std::size_t capacity = 0;

  void open(cl_device_id device) {
    cl_int status = CL_SUCCESS;
    context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status), check(status, "clCreateContext");
    queue = clCreateCommandQueue(context, device, 0, &status), check(status, "clCreateCommandQueue");
    program = clCreateProgramWithSource(context, 1, &kKernel, nullptr, &status), check(status, "clCreateProgramWithSource");
    check(clBuildProgram(program, 1, &device, "", nullptr, nullptr), "clBuildProgram");
    kernel = clCreateKernel(program, "along", &status), check(status, "clCreateKernel");
  }
  ~OpenCl() {
    for (cl_mem buffer : {a, b}) if (buffer != nullptr) clReleaseMemObject(buffer);
    if (kernel != nullptr) clReleaseKernel(kernel);
    if (program != nullptr) clReleaseProgram(program);
    if (queue != nullptr) clReleaseCommandQueue(queue);
    if (context != nullptr) clReleaseContext(context);
  }
  void reserve(std::size_t cells) {
    if (cells <= capacity) return;
    for (cl_mem* buffer : {&a, &b}) {
      if (*buffer != nullptr) clReleaseMemObject(std::exchange(*buffer, nullptr));
      capacity = 0;
      cl_int status = CL_SUCCESS;
      *buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, cells * sizeof(int), nullptr, &status), check(status, "clCreateBuffer");
    }
    capacity = cells;
  }
  void run(std::vector<int>& cells, const std::array<int, 3>& size) {
    reserve(cells.size());
    const std::size_t bytes = cells.size() * sizeof(int), global = cells.size();
    check(clEnqueueWriteBuffer(queue, a, CL_TRUE, 0, bytes, cells.data(), 0, nullptr, nullptr), "write");
    int stride = 1;
    for (const int n : size) {
      check(clSetKernelArg(kernel, 0, sizeof(cl_mem), &a), "arg"), check(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b), "arg");
      check(clSetKernelArg(kernel, 2, sizeof(int), &n), "arg"), check(clSetKernelArg(kernel, 3, sizeof(int), &stride), "arg");
      check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
      std::swap(a, b), stride *= n;
    }
    check(clEnqueueReadBuffer(queue, a, CL_TRUE, 0, bytes, cells.data(), 0, nullptr, nullptr), "read");
  }
};

DistanceTransform::DistanceTransform(const std::string& device) {
  if (device == "cpu") return;
  std::string log;
  for (const auto& found : srf_engine::compute::opencl_devices(device, log)) {
    try {
      auto gpu = std::make_unique<OpenCl>();
      gpu->open(found.device);
      gpu_ = std::move(gpu), name_ = found.kind + ": " + found.name;
      return;
    } catch (const std::exception& error) {
      log += found.kind + " (" + found.name + ") 실패: " + error.what() + " · ";
    }
  }
  std::fprintf(stderr, "[esdf] GPU 를 못 써 cpu 로: %s\n", log.c_str());
}

std::vector<float> DistanceTransform::distance_to(const std::vector<EsdfCell>& cells, EsdfCell site, const std::array<int, 3>& size, double voxel_size) {
  if (gpu_ == nullptr || cells.empty()) return srf_point_cloud_reconstruction::distance_to(cells, site, size, voxel_size);
  std::vector<int> squared(cells.size());
  for (std::size_t i = 0; i < cells.size(); ++i) squared[i] = cells[i] == site ? 0 : kFar;
  try {
    gpu_->run(squared, size);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[esdf] %s 실패, cpu 로: %s\n", name_.c_str(), error.what());
    gpu_.reset(), name_ = "cpu";
    return srf_point_cloud_reconstruction::distance_to(cells, site, size, voxel_size);
  }
  std::vector<float> out(cells.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = squared[i] >= kFar ? std::numeric_limits<float>::infinity() : std::sqrt(static_cast<float>(squared[i])) * static_cast<float>(voxel_size);
  return out;
}

}  // namespace srf_point_cloud_reconstruction
#else
namespace srf_point_cloud_reconstruction {
struct DistanceTransform::OpenCl {};
DistanceTransform::DistanceTransform(const std::string& device) {
  if (device != "cpu") std::fprintf(stderr, "[esdf] OpenCL 없이 지어 cpu 로\n");
}
std::vector<float> DistanceTransform::distance_to(const std::vector<EsdfCell>& cells, EsdfCell site, const std::array<int, 3>& size, double voxel_size) {
  return srf_point_cloud_reconstruction::distance_to(cells, site, size, voxel_size);
}
}  // namespace srf_point_cloud_reconstruction
#endif

srf_point_cloud_reconstruction::DistanceTransform::~DistanceTransform() = default;
