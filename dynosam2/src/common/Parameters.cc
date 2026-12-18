#include "dynosam2/common/Parameters.hpp"

#include <config_utilities/config_utilities.h>
#include <config_utilities/parsing/yaml.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

DEFINE_bool(use_fullgraph, false, "If the full graph estimator should be used");

// Prototype (object tracking with 3D predicted boxes); read as FLAGS_* in
// DynamicSlam.cc and FeatureTracker.cc until kept
DEFINE_string(object_tracker, "byte",
              "Object tracker used with inference: byte (ByteTrack), byte3d "
              "(ByteTrack associating with boxes predicted from the estimated "
              "object states), factor_graph (discrete factor-graph "
              "association with those predictions, existence per track) or "
              "factor_graph_dynamics (factor_graph plus a 3D dynamics term "
              "per hypothesis; prototype)");
DEFINE_string(byte3d_box_predictor, "landmarks",
              "Box predictor of the byte3d tracker: landmarks (box around the "
              "projected landmarks) or motion_shift (the last box moved by the "
              "projected motion)");
DEFINE_int32(
    object_prior_velocity_span, 5,
    "object tracking prior: the object's body velocity is differenced "
    "over this many states back (same anchor segment), to average out "
    "frame-to-frame pose noise. TESTING ONLY: the estimates themselves "
    "should hold smoothed velocities (see DoGraph::getBodyVelocity).");
DEFINE_int32(byte3d_max_prior_age, 30,
             "Objects whose last state is more frames old than this are left "
             "out of the byte3d tracker's prior");
DEFINE_bool(byte3d_keep_lost_with_prior, false,
            "byte3d tracker: keep lost tracks for --byte3d_max_prior_age "
            "frames (as long as the prior can predict them) instead of "
            "ByteTrack's 15");
DEFINE_bool(fg_tracker_use_depth, true,
            "factor_graph tracker: use each detection's depth (median of the "
            "depth image in its mask; RGB-D only) in the association");
DEFINE_double(fg_tracker_p_detect, 0.8,
              "factor_graph tracker: detection probability of a visible track");
DEFINE_double(fg_tracker_delete_threshold, 0.05,
              "factor_graph tracker: tracks are deleted below this existence "
              "probability");
DEFINE_bool(tracker_debug_output, false,
            "byte3d / factor_graph tracker: write a debug image and csv rows "
            "per frame to <output_path>/tracker_debug");
DEFINE_bool(estimate_dynamic_objects, true,
            "If dynamic objects should be estimated for");
DEFINE_bool(log_trajectories, false, "If trajectories should be logged.");
DEFINE_bool(enable_vio_matching, false,
            "VIO map matching: descriptor matching of each new VIO keyframe "
            "against landmarks of recent keyframes that optical flow lost; "
            "verified matches are merged into the landmarks");
DEFINE_bool(vio_matching_spatial_support_views, true,
            "VIO map matching also against spatial support views: keyframes "
            "older than the recent ones and near the current pose in the "
            "keyframe spatial index");

namespace dyno2 {

DebugParams::DebugParams()
    : use_fullgraph(FLAGS_use_fullgraph),
      estimate_dynamic_objects(FLAGS_estimate_dynamic_objects),
      log_trajectories(FLAGS_log_trajectories),
      enable_vio_matching(FLAGS_enable_vio_matching),
      vio_matching_spatial_support_views(
          FLAGS_vio_matching_spatial_support_views) {}

void PipelineParameters::loadFromYaml(const std::string& file_path) {
  *this = config::fromYamlFile<PipelineParameters>(file_path);
  LOG(INFO) << config::toString(*this);
}

void declare_config(EstimationParameters& config) {
  using namespace config;
  name("EstimationParameters");

  field(config.num_static_keyframes, "num_static_keyframes");
  field(config.num_recent_keyframes, "num_recent_keyframes");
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
