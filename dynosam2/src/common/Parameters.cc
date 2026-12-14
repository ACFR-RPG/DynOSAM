#include "dynosam2/common/Parameters.hpp"

#include <config_utilities/config_utilities.h>
#include <config_utilities/parsing/yaml.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

DEFINE_bool(use_fullgraph, false, "If the full graph estimator should be used");
DEFINE_bool(estimate_dynamic_objects, true,
            "If dynamic objects should be estimated for");
DEFINE_bool(log_trajectories, false, "If trajectories should be logged.");
DEFINE_int32(vio_map_matching, 0,
             "Descriptor matching of new VIO keyframes against the previous "
             "keyframe's landmarks: 0 off, 1 match and log only, 2 match and "
             "merge the matched tracks into the landmarks");
DEFINE_int32(debug_drop_tracks_every, 0,
             "Test of the VIO map matching: every N frames drop every other "
             "established background track (re-detected under new ids), and "
             "force the next frame to be a keyframe. 0 = off");
DEFINE_string(vio_map_matching_descriptor, "brisk",
              "Descriptor for the VIO map matching: brisk or brief");
DEFINE_bool(vio_map_matching_debug_images, false,
            "Write a debug image per VIO keyframe of the map matching to "
            "<output_path>/vio_map_matching");

namespace dyno2 {

DebugParams::DebugParams()
    : use_fullgraph(FLAGS_use_fullgraph),
      estimate_dynamic_objects(FLAGS_estimate_dynamic_objects),
      log_trajectories(FLAGS_log_trajectories) {}

void PipelineParameters::loadFromYaml(const std::string& file_path) {
  *this = config::fromYamlFile<PipelineParameters>(file_path);
  LOG(INFO) << config::toString(*this);
}

void declare_config(EstimationParameters& config) {
  using namespace config;
  name("EstimationParameters");

  field(config.num_static_keyframes, "num_static_keyframes");
  field(config.num_keyframe_candidates, "num_keyframe_candidates");
  field(config.num_dynamic_keyframes, "num_dynamic_keyframes");
  field(config.enforce_realtime, "enforce_realtime");
  field(config.realtime_static_min_iterations,
        "realtime_static_min_iterations");
  field(config.realtime_static_max_iterations,
        "realtime_static_max_iterations");
  field(config.realtime_dynamic_min_iterations,
        "realtime_dynamic_min_iterations");
  field(config.realtime_dynamic_max_iterations,
        "realtime_dynamic_max_iterations");
  field(config.realtime_time_limit, "realtime_time_limit");
}

void declare_config(FrontendParameters& config) {
  using namespace config;
  name("FrontendParameters");
  field(config.prefer_provided_object_detection,
        "prefer_provided_object_detection");
  field(config.detection_model, "detection_model");
}

void declare_config(PipelineParameters& config) {
  using namespace config;
  name("PipelineParameters");

  field(config.frontend, "frontend_parameters");
  field(config.estimator, "estimator_parameters");
}

}  // namespace dyno2
