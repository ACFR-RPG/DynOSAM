#pragma once

#include <config_utilities/config_utilities.h>

#include <string>

namespace dyno2 {

/// @brief These are loaded from FLAG files of the same name instead of yaml
/// files!
struct DebugParams {
  bool use_fullgraph;
  bool estimate_dynamic_objects;
  bool log_trajectories;
  //! VIO map matching of new keyframes (Frontend::matchToVioMap)
  bool enable_vio_matching;
  //! Map matching also against spatial support views: older keyframes near
  //! the current pose (VioGraph::selectSupportViews)
  bool vio_matching_spatial_support_views;

  DebugParams();
};

struct EstimationParameters {
  //! Number of keyframes in the optimisation window
  int num_static_keyframes{5};
  //! Map matching: number of most recent keyframes (local keyframes
  //! included) the recent support views are chosen from, by visibility from
  //! the current pose (VioGraph::selectSupportViews)
  int num_recent_keyframes{10};
  //! Number of previous dynamic keyframes to the BA window too
  int num_dynamic_keyframes{1};
  bool enforce_realtime{false};
  //! Minimum number of iterations that is always performed
  int realtime_static_min_iterations{2};
  //! Maximum number of iterations, even if not converged
  int realtime_static_max_iterations{10};
  //! Minimum number of iterations that is always performed
  int realtime_dynamic_min_iterations{3};
  //! Maximum number of iterations, even if not converged
  int realtime_dynamic_max_iterations{10};
  //! Time budget for realtime opimisation (seconds)
  double realtime_time_limit{0.03};
};

struct FrontendParameters {
  bool prefer_provided_object_detection{true};
  //! Attempt to aligned the initial pose with the gravity vector provided by
  //! the IMU Ignored if no IMU present or not in IMU mode
  bool attempt_initial_pose_alignment{true};
  std::string detection_model{"yolov8n-seg.pt"};

  struct Tracker {
    //! Maximum number of keypoints to detect
    size_t max_nr_kepoints_extaction;
    //! Desired number of features to track
    size_t max_nr_desired_tracks;
    //! Minimum number of tracks before redetection
    size_t min_nr_tracks;
    size_t min_distance_btw_tracked_and_detected;
  };

  Tracker static_tracks{1000, 500, 400, 8};
  // TODO: most of this should really be a function of the object SIZE
  //  since we dont want to try and re-detect ALL the time if the object is too
  //  small to even get 300 features (this)
  Tracker dynamic_tracks{350, 300, 10, 3};

  // GeometricSolve static_geometric_solve;
  // GeometricSolve dynamic_geometric_solve;
};

struct PipelineParameters {
  FrontendParameters frontend;
  EstimationParameters estimator;
  DebugParams debug;

  void loadFromYaml(const std::string& file_path);
};

void declare_config(FrontendParameters& config);
void declare_config(EstimationParameters& config);
void declare_config(PipelineParameters& config);

}  // namespace dyno2
