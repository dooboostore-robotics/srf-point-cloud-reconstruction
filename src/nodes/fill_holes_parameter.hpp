#pragma once

// 파라미터 fill_holes 의 값: point_cloud_reconstruction (면) 과 gaussian_splatting (저장하는 스플랫) 이 같이 쓴다
#include <limits>
#include <optional>
#include <string>

#include "srf_engine/parameter/parameter_rejected_error.hpp"
#include "srf_engine/parameter/parameter_type_error.hpp"
#include "srf_engine/util/strings.hpp"

namespace srf_point_cloud_reconstruction {

// 덮을 구멍의 지름 (m): none 0 · full 무한 · 숫자 (> 0). 다른 글이면 nullopt
inline std::optional<double> fill_holes_diameter(const std::string& text) {
  if (text == "none") return 0.0;
  if (text == "full") return std::numeric_limits<double>::infinity();
  const auto value = srf_engine::strings::to_double(text);
  return value && *value > 0.0 ? value : std::nullopt;
}

// declare(검사) 로 선언한다: 못 쓰는 값 · 글자가 아닌 값의 거절 글이 두 노드에서 같게
template <class Declare>
auto declare_fill_holes(Declare declare) {
  try {
    return declare([](const std::string& v) {
      if (!fill_holes_diameter(v)) throw srf_engine::ParameterRejectedError("fill_holes: '" + v + "' 는 못 쓴다 — \"none\" · \"full\" 또는 0 보다 큰 지름 (m, 예: \"0.15\")");
      return true;
    });
  } catch (const srf_engine::ParameterTypeError& error) {
    throw srf_engine::ParameterTypeError(std::string(error.what()) + " — none · full · 지름 (m) 을 글자로 받는다. yaml 에서는 따옴표로: fill_holes: \"0.15\"");
  }
}

}  // namespace srf_point_cloud_reconstruction
