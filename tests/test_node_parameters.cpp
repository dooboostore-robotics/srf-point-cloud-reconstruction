// PointCloudReconstructionNode parameters: tuning values change through <node>/set_parameters, wiring (topics, frame, path) is read-only
#include <string>

#include "srf_engine/context.hpp"
#include "srf_engine/msgs/rcl_interfaces.hpp"
#include "srf_engine/node.hpp"
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"
#include "test_framework.hpp"

namespace {
namespace rcl = srf_engine::msgs::rcl_interfaces;

rcl::SetParametersResponse set(srf_engine::Node& client, const std::string& node, rcl::Parameter parameter) {
  rcl::SetParametersRequest request;
  request.parameters.push_back(std::move(parameter));
  return client.call_service<rcl::SetParametersRequest, rcl::SetParametersResponse>(node + "/set_parameters", request);
}
}  // namespace

SRF_TEST(reconstruction_node_tuning_changes_and_wiring_is_read_only) {
  srf_engine::Context context;
  srf_point_cloud_reconstruction::PointCloudReconstructionNode node(context, "pcr", {{"device", std::string("cpu")}});
  srf_engine::Node client(context, "pcr_client");
  rcl::Parameter mesher;
  mesher.name = "mesher";
  mesher.value.type = static_cast<std::uint8_t>(rcl::ParameterType::String);
  mesher.value.string_value = "marching_cubes";
  auto response = set(client, "pcr", mesher);
  CHECK(!response.results.empty() && response.results[0].successful);
  CHECK_EQ(std::string("marching_cubes"), node.get_parameter_as<std::string>("mesher"));
  mesher.value.string_value = "nope";  // unknown mesher: the validator rejects it
  response = set(client, "pcr", mesher);
  CHECK(!response.results.empty() && !response.results[0].successful);
  rcl::Parameter fill = mesher;
  fill.name = "fill_holes";
  for (const auto& [text, good] : {std::pair{"0.15", true}, {"full", true}, {"none", true}, {"0", false}, {"-0.1", false}, {"0.15m", false}, {"inf", false}, {"", false}, {"all", false}}) {
    fill.value.string_value = text;
    response = set(client, "pcr", fill);
    CHECK(!response.results.empty() && response.results[0].successful == good);
  }
  CHECK_EQ(std::string("none"), node.get_parameter_as<std::string>("fill_holes"));
  fill.value.string_value = "0.3";
  CHECK(set(client, "pcr", fill).results[0].successful && node.get_parameter_as<std::string>("fill_holes_initial") == "none");  // 켤 때의 값은 남는다
  std::string message;  // an unquoted yaml number: the error says how to write it
  try {
    srf_point_cloud_reconstruction::PointCloudReconstructionNode wrong(context, "pcr_yaml", {{"device", std::string("cpu")}, {"fill_holes", 0.15}});
  } catch (const srf_engine::ParameterTypeError& error) {
    message = error.what();
  }
  CHECK(message.find("fill_holes: \"0.15\"") != std::string::npos);
  rcl::Parameter voxel;
  voxel.name = "voxel_size";
  voxel.value.type = static_cast<std::uint8_t>(rcl::ParameterType::Double);
  voxel.value.double_value = 0.02;
  response = set(client, "pcr", voxel);
  CHECK(!response.results.empty() && response.results[0].successful);
  rcl::Parameter topic;
  topic.name = "cloud_topic";
  topic.value.type = static_cast<std::uint8_t>(rcl::ParameterType::String);
  topic.value.string_value = "other/points";
  response = set(client, "pcr", topic);
  CHECK(!response.results.empty() && !response.results[0].successful);
  CHECK_EQ(std::string("camera/depth/color/points"), node.get_parameter_as<std::string>("cloud_topic"));
}
