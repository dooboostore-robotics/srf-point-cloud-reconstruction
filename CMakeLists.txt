cmake_minimum_required(VERSION 3.25)
project(srf_point_cloud_reconstruction VERSION 0.0.1 LANGUAGES CXX)

# A parent's SRF_BUILD_TESTS (e.g. an app that turns tests off before add_subdirectory) decides the default.
set(_srf_point_cloud_reconstruction_tests_default ${PROJECT_IS_TOP_LEVEL})
if(NOT PROJECT_IS_TOP_LEVEL AND DEFINED SRF_BUILD_TESTS)
  set(_srf_point_cloud_reconstruction_tests_default ${SRF_BUILD_TESTS})
endif()

# srf_engine::srf_engine comes from the parent project, or from a srf-engine checkout (default: next to this repo).
if(NOT TARGET srf_engine::srf_engine)
  set(SRF_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../srf-engine" CACHE PATH "srf-engine checkout (fetched from GitHub when missing)")
  set(SRF_ENGINE_GIT_TAG "main" CACHE STRING "srf-engine branch or tag to fetch when there is no checkout")
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(SRF_BUILD_TESTS OFF)
  set(SRF_BUILD_BENCH OFF)
  if(EXISTS "${SRF_ENGINE_DIR}/CMakeLists.txt")
    add_subdirectory(${SRF_ENGINE_DIR} srf_engine_build)
  else()  # not next to this repo: fetch it once on the first configure
    include(FetchContent)
    FetchContent_Declare(srf_engine GIT_REPOSITORY https://github.com/dooboostore-robotics/srf-engine.git GIT_TAG ${SRF_ENGINE_GIT_TAG} GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(srf_engine)
  endif()
endif()


# srf_tf::srf_tf (TF buffer, listener, broadcasters): from the parent project, or a srf-tf checkout next to this repo.
if(NOT TARGET srf_tf::srf_tf)
  set(SRF_TF_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../srf-tf" CACHE PATH "srf-tf checkout (fetched from GitHub when missing)")
  if(EXISTS "${SRF_TF_DIR}/CMakeLists.txt")
    add_subdirectory(${SRF_TF_DIR} srf_tf_build)
  else()
    include(FetchContent)
    FetchContent_Declare(srf_tf GIT_REPOSITORY https://github.com/dooboostore-robotics/srf-tf.git GIT_TAG main GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(srf_tf)
  endif()
endif()

option(SRF_POINT_CLOUD_RECONSTRUCTION_BUILD_TESTS "Build srf_point_cloud_reconstruction tests" ${_srf_point_cloud_reconstruction_tests_default})

# 3D reconstruction from point clouds (nvblox-like): TSDF map (cpu, or GPU through OpenCL), objects on the floor as boxes,
# and the point_cloud_reconstruction node (point cloud + TF + map in, 3D object markers and the surface out).
add_library(srf_point_cloud_reconstruction STATIC
  src/cloud_io.cpp
  src/tsdf_map.cpp
  src/surface_mesher.cpp
  src/tsdf_cpu.cpp
  src/object_boxes.cpp
  src/robot_body.cpp
  src/floor_fit.cpp
  src/nodes/point_cloud_reconstruction_node.cpp
)
add_library(srf_point_cloud_reconstruction::srf_point_cloud_reconstruction ALIAS srf_point_cloud_reconstruction)
target_include_directories(srf_point_cloud_reconstruction PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(srf_point_cloud_reconstruction PUBLIC srf_engine::srf_engine srf_tf::srf_tf)
target_compile_options(srf_point_cloud_reconstruction PRIVATE -Wall -Wextra -Wpedantic)

# TSDF on the GPU through OpenCL (NVIDIA = cuda · AMD/Intel = gpu · Apple = mps). Without OpenCL: cpu only
find_package(OpenCL QUIET)
if(OpenCL_FOUND)
  target_sources(srf_point_cloud_reconstruction PRIVATE src/tsdf_opencl.cpp)
  target_link_libraries(srf_point_cloud_reconstruction PRIVATE OpenCL::OpenCL)
  target_compile_definitions(srf_point_cloud_reconstruction PRIVATE SRF_POINT_CLOUD_RECONSTRUCTION_HAS_OPENCL=1)
  message(STATUS "srf_point_cloud_reconstruction: OpenCL found — TSDF device auto = cuda → gpu → mps → cpu")
else()
  message(STATUS "srf_point_cloud_reconstruction: no OpenCL — TSDF on cpu only")
endif()

if(SRF_POINT_CLOUD_RECONSTRUCTION_BUILD_TESTS)
  get_target_property(SRF_ENGINE_SOURCE_DIR srf_engine SOURCE_DIR)  # the engine's test framework (srf-engine/tests)
  enable_testing()
  add_executable(srf_point_cloud_reconstruction_tests
    tests/test_cloud_io.cpp
    tests/test_tsdf_map.cpp
    tests/test_object_boxes.cpp
    tests/test_robot_body.cpp
    tests/test_floor_fit.cpp
    tests/test_node_parameters.cpp
    ${SRF_ENGINE_SOURCE_DIR}/tests/test_main.cpp)
  target_include_directories(srf_point_cloud_reconstruction_tests PRIVATE ${SRF_ENGINE_SOURCE_DIR}/tests src)
  target_link_libraries(srf_point_cloud_reconstruction_tests PRIVATE srf_point_cloud_reconstruction::srf_point_cloud_reconstruction)
  if(OpenCL_FOUND)  # the cpu / GPU parity test (skipped on machines without a GPU)
    target_compile_definitions(srf_point_cloud_reconstruction_tests PRIVATE SRF_POINT_CLOUD_RECONSTRUCTION_HAS_OPENCL=1)
  endif()
  target_compile_options(srf_point_cloud_reconstruction_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME srf_point_cloud_reconstruction_tests COMMAND srf_point_cloud_reconstruction_tests)
endif()

install(TARGETS srf_point_cloud_reconstruction ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
