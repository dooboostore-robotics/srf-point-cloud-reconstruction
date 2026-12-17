#pragma once

// read_cloud · make_cloud 는 srf-engine 으로 옮겼다 (cartographer 등도 쓴다) — 여기 이름은 그대로 둔다
#include "srf_engine/cloud_io.hpp"

namespace srf_point_cloud_reconstruction {
using srf_engine::make_cloud;
using srf_engine::read_cloud;
}  // namespace srf_point_cloud_reconstruction
