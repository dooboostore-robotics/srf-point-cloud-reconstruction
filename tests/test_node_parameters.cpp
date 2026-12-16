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
