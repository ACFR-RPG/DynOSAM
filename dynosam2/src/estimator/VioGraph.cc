#include "dynosam2/estimator/VioGraph.hpp"

#include <gtsam/linear/linearExceptions.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/nonlinear/DoglegOptimizer.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/StereoFactor.h>

#include <algorithm>
#include <functional>

#include "dynosam2/frontend/Utils.hpp"
#include "dynosam_common/utils/TimingStats.hpp"
#include "dynosam_opt/FactorGraphTools.hpp"
#include "dynosam_opt/NonlinearOptimizer.hpp"
#include "dynosam_opt/factors/FixedStereoFactor.hpp"
#include "dynosam_sensors/RGBDCamera.hpp"

namespace dyno2 {

VioGraph::VioGraph(dyno::Camera::Ptr camera) : Base(camera) {}

void VioGraph::addImu(dyno::CombinedPIMParamPtr imu_config,
                      const ImuError::Bias& initial_bias) {
  CHECK_NOTNULL(imu_config);
  imu_config_ = imu_config;
  initial_bias_ = initial_bias;
}

void VioGraph::initaliseStates(ViFrame::Ptr frame, const gtsam::Pose3& pose) {
  VioGraphState& state = initaliseStatesWithPose(frame, pose);
  setStateVelocityFromPose(state);
}

void VioGraph::initaliseStates(ViFrame::Ptr frame,
                               const PoseVelocity3& state_W) {
  initaliseStates(frame, state_W.pose, state_W.velocity);
}

void VioGraph::initaliseStates(ViFrame::Ptr frame, const gtsam::Pose3& pose,
                               const Velocity3& velocity_W) {
  VioGraphState& state = initaliseStatesWithPose(frame, pose);
  state.velocity_W = velocity_W;
}

VioGraphState& VioGraph::initaliseStatesWithPose(ViFrame::Ptr frame,
                                                 const gtsam::Pose3& pose) {
  const dyno::TemporalObjectId id = frame->temporalObjectId();
  CHECK(!frames_.exists(id));
  frames_[id] = frame;

  const dyno::FrameId frame_id = id.frame_id;
  VioGraphState& state = this->state(frame_id);
  state.timestamp = frame->timestamp;
  state.frame_id = frame_id;
  state.pose_W = pose;

  // IMU bias: a random walk, so a new state starts from the previous state's
  // bias (the initial bias for the first state)
  VioGraphState* previous_state{nullptr};
  state.bias = stateByAge(frame_id, 1, previous_state) ? previous_state->bias
                                                       : initial_bias_;

  return state;
}

Timestamp VioGraph::getTimestamp(dyno::FrameId frame_id) const {
  return this->state(frame_id).timestamp;
}

void VioGraph::setPose(dyno::FrameId frame_id, const gtsam::Pose3& pose) {
  const std::lock_guard<std::mutex> guard(mutex_);
  this->state(frame_id).pose_W = pose;
}

void VioGraph::setVelocity(dyno::FrameId frame_id,
                           const Velocity3& velocity_W) {
  this->state(frame_id).velocity_W = velocity_W;
}

void VioGraph::setVelocityFromPose(dyno::FrameId frame_id) {
  VioGraphState& current_state = this->state(frame_id);
  setStateVelocityFromPose(current_state);
}

void VioGraph::setStateVelocityFromPose(VioGraphState& current_state) {
  VioGraphState* previous_state{nullptr};
  if (!stateByAge(current_state.frame_id, 1, previous_state)) {
    // no previous state, so hopefully velocity is zero?
    return;
  }

  CHECK_NOTNULL(previous_state);
  const dyno::Timestamp dt =
      current_state.timestamp - previous_state->timestamp;
  current_state.velocity_W =
      computeWorldVelocity(previous_state->pose_W, current_state.pose_W, dt);
}

const VioGraphState& VioGraph::getVioState(dyno::FrameId frame_id) const {
  return this->state(frame_id);
}

PoseVelocity3 VioGraph::getVioPoseVelocity(dyno::FrameId frame_id) const {
  const std::lock_guard<std::mutex> guard(mutex_);
  const auto& state = this->state(frame_id);
  return PoseVelocity3{state.pose_W, state.velocity_W};
}

const gtsam::Pose3& VioGraph::getPose(dyno::FrameId frame_id) const {
  const std::lock_guard<std::mutex> guard(mutex_);
  return this->state(frame_id).pose_W;
}

const Velocity3& VioGraph::getVelocity(dyno::FrameId frame_id) const {
  return this->state(frame_id).velocity_W;
}

const std::set<dyno::FrameId>& VioGraph::keyFrames() const {
  return keyframes_;
}

bool VioGraph::poseExists(dyno::FrameId frame_id) const {
  return stateExists(frame_id);
}

bool VioGraph::getMapPoint(dyno::TrackletId id, MapPoint& map_point) const {
  dyno::Landmark lmk;
  if (!this->getLandmark(id, lmk)) {
    return false;
  }
  map_point = MapPoint{lmk, dyno::background_label, id};
  return true;
}

size_t VioGraph::getMapPoints(MapPointVector& map_points) const {
  const LandmarkMap& landmark_map = this->asLandmarkMap();
  const size_t n = landmark_map.numLandmarks();
  map_points = MapPointVector(n);
  for (const auto& [id, lmk] : landmark_map) {
    map_points.push_back(MapPoint{lmk, dyno::background_label, id});
  }
  return map_points.size();
}

size_t VioGraph::getMapPoints(MapPoints& map_points) const { return 0; }

bool VioGraph::pruneKeyframes(size_t num_keyframes, size_t num_motion_frames) {
  // we do this until we fix speed with covisiblity and growing checks as we
  // hae to remove observations to do that!
  dyno::utils::ChronoTimingStats timer_t("vio_graph.prune_kf");
  std::set<dyno::FrameId> keyframes;

  // Try the most recent keyframes first.
  size_t added_kfs = 0;
  for (auto it = keyframes_.rbegin();
       it != keyframes_.rend() && added_kfs < num_keyframes; ++it) {
    // add_unique(*it);
    keyframes.insert(*it);
    ++added_kfs;
  }

  // Obtain the keyframes that were pruned.
  std::vector<dyno::FrameId> pruned_keyframes;
  pruned_keyframes.reserve(keyframes_.size() - keyframes.size());

  std::set_difference(keyframes_.begin(), keyframes_.end(), keyframes.begin(),
                      keyframes.end(), std::back_inserter(pruned_keyframes));

  // release image memory. We only store images for keyframes
  for (dyno::FrameId pruned_frame : pruned_keyframes) {
    getFramePtr(pruned_frame)->releaseImages();
  }

  // Update keyframes.
  keyframes_ = std::move(keyframes);
  return true;

  // missing tracking...

  // VLOG(10) << "Beginning keyframe pruing: Initial set="
  //          << container_to_string(keyframes_);

  // // we still have a good number of keyframes
  // if (keyframes_.size() <= num_keyframes) {
  //   return false;
  // }

  // {
  //   // only compute if necessary
  //   utils::ChronoTimingStats t("vio_graph.prune_kf.compute_covis");
  //   computeCovisibilities();
  // }

  // utils::ChronoTimingStats t("vio_graph.prune_kf.loop");
  // while (keyframes_.size() > num_keyframes) {
  //   const FrameId current_keyframe_id = currentKeyframeId();
  //   const FrameId current_frame_id = currentFrameId();

  //   auto min_it = keyframes_.end();
  //   int min_obs = std::numeric_limits<int>::max();

  //   for (auto it = keyframes_.begin(); it != keyframes_.end(); ++it) {
  //     const FrameId keyframe = *it;

  //     const int coObs = std::max(covisibilities(current_frame_id, keyframe),
  //                                covisibilities(current_keyframe_id,
  //                                keyframe));

  //     // Preserve the oldest keyframe if it has sufficient covisibility.
  //     if (keyframe == *keyframes_.begin() && coObs >= 2) {
  //       continue;
  //     }

  //     if (coObs < min_obs) {
  //       min_obs = coObs;
  //       min_it = it;
  //     }
  //   }

  //   // Fall back to the oldest keyframe if every candidate was skipped.
  //   if (min_it == keyframes_.end()) {
  //     min_it = keyframes_.begin();
  //   }

  //   keyframes_.erase(min_it);
  // }

  // VLOG(10) << "After keyframe pruing: " << container_to_string(keyframes_);
  // return true;
}

bool VioGraph::setKeyframe(dyno::FrameId id, bool is_keyframe) {
  CHECK(is_keyframe);
  keyframes_.insert(id);

  // state should exist!
  states_.at(id).is_keyframe = true;
  return true;
}

bool VioGraph::isKeyframe(dyno::FrameId id) const {
  auto it = states_.find(id);
  if (it == states_.end()) {
    return false;
  }
  return it->second.is_keyframe;
}

size_t VioGraph::removeOutliers(ViFrame::Ptr frame,
                                std::vector<dyno::TrackletId>& tids_removed) {
  const auto fid = frame->getFrameId();
  const gtsam::Pose3 X_W_k_inv = this->getPose(fid).inverse();

  auto constructBounds = [this](ViFrame::Ptr frame) -> BoundsChecker {
    cv::Mat object_mask;
    if (!frame->getObjectMask(object_mask)) {
      // if no mask, fill in image with background label of correct size
      // must pass a mask to bounds checker to satisfy the id check, which in
      // this case will always return true
      const auto cam_params = camera_->getParams();
      object_mask = cv::Mat(cam_params.imageSize(),
                            dyno::ImageType::MotionMask::OpenCVType,
                            dyno::background_label);
    }
    return BoundsChecker(object_mask);
  };
  // bounds checker for the projected point and
  const BoundsChecker bounds_checker = constructBounds(frame);

  // num inlier
  int ctr = 0;
  // check against all measurements not just the ones that are in the map
  // although this should be most of them.
  gtsam::Point2 pt, proj;
  for (size_t i = 0; i < frame->numKeypoints(); i++) {
    const dyno::TrackletId tid = frame->ids[i];

    MapPoint map_point;
    if (!getMapPoint(tid, map_point)) {
      // not yet in the map
      continue;
    }

    frame->getKeypointByIndex(i, pt);

    bool remove = false;
    const gtsam::Point3 p_C = X_W_k_inv * map_point.p_W;
    if (camera_->projectSafe(p_C, &proj)) {
      // too high reprojection error or the projected point lands on an object!
      if ((proj - pt).norm() > 4.0 ||
          !bounds_checker(proj, dyno::background_label)) {
        remove = true;
      }
    } else {
      remove = true;
    }

    if (!remove) {
      ++ctr;
    }
    // try remove the measurement if it exists in the observation map!
    else if (removeMeasurement(dyno::KeypointIdentifier(fid, tid))) {
      tids_removed.push_back(tid);
    }
  }

  return ctr;
}

void VioGraphEstimator::addOutsideObservations(
    dyno::FrameId anchor_frame, const dyno::TrackletIds& tracklets,
    size_t max_observers, gtsam::Values& values,
    gtsam::NonlinearFactorGraph& graph) const {
  using GenericStereoFactor =
      gtsam::GenericStereoFactor<gtsam::Pose3, dyno::Landmark>;
  const auto fixed_pose_noise = gtsam::noiseModel::Isotropic::Sigma(6u, 0.0001);

  for (dyno::TrackletId tracklet_id : tracklets) {
    const auto lmk_node = observations_->getLandmark(tracklet_id);
    CHECK(lmk_node);

    // Keyframes before the window that observed this landmark
    std::vector<dyno::FrameId> observers;
    for (const auto& frame_node : lmk_node->getSeenFrames()) {
      const dyno::FrameId k = frame_node->frameId();
      if (k < anchor_frame && isKeyframe(k) && poseExists(k)) {
        observers.push_back(k);
      }
    }
    // Use the most recent ones: closest in time to the window
    std::sort(observers.begin(), observers.end(), std::greater<>());
    if (observers.size() > max_observers) {
      observers.resize(max_observers);
    }

    const gtsam::Symbol lmk_sym('l', tracklet_id);
    for (dyno::FrameId k : observers) {
      // Outside pose: a variable held at its current estimate
      const gtsam::Symbol pose_sym('x', k);
      if (!values.exists(pose_sym)) {
        values.insert(pose_sym, getPose(k));
        graph.addPrior<gtsam::Pose3>(pose_sym, getPose(k), fixed_pose_noise);
      }

      auto [measurement, model] = lmk_node->getMeasurement(k);
      model = dyno::factor_graph_tools::robustifyCauchy(cauchy_k_, model);
      graph.emplace_shared<GenericStereoFactor>(measurement, model, pose_sym,
                                                lmk_sym, K_stereo_);
    }
  }
}

void VioGraphEstimator::optimize(dyno::FrameId frame_id,
                                 std::vector<dyno::FrameId>& frames_affected,
                                 bool only_states) {
  // covisible tracklets
  //  auto frame_node_ptr = observations_->getFrame(frame_id);
  dyno::utils::ChronoTimingStats timer_t("vio_graph.opt");
  // BA window: every active keyframe plus the previous and current frames.
  // This is the same keyframe set used for the keyframe decision and
  // triangulation, so every landmark is refined against every keyframe it was
  // triangulated from. keyframes_ is pruned to num_static_keyframes only after
  // this BA, so when k is a new keyframe it is already in keyframes_ and the
  // window holds num_static_keyframes older keyframes, k-1 and k.
  const std::set<dyno::FrameId>& keyframes = keyframes_;

  std::vector<dyno::FrameId> frames_to_try(keyframes.begin(), keyframes.end());
  frames_to_try.reserve(keyframes.size() + 2);

  const auto add_unique = [&frames_to_try](dyno::FrameId id) {
    if (std::find(frames_to_try.begin(), frames_to_try.end(), id) ==
        frames_to_try.end()) {
      frames_to_try.push_back(id);
    }
  };
  add_unique(frame_id - 1);
  add_unique(frame_id);

  // Frames must be in order (the anchor is the oldest frame)
  std::sort(frames_to_try.begin(), frames_to_try.end());

  // Covisibility within the window: shared landmarks between each pair of
  // frames, built from the landmarks observed at the window frames only (cost
  // independent of the map size)
  dyno::utils::ChronoTimingStats covis_t("vio_graph.opt.covis");
  const std::vector<dyno::FrameId> window_frames(frames_to_try.begin(),
                                                 frames_to_try.end());
  dyno::FastUnorderedMap<dyno::FrameId, dyno::TrackletIds> observed_by_frame;
  for (dyno::FrameId k0 : window_frames) {
    observed_by_frame[k0] = observedMapTracklets(k0, dyno::background_label);
  }
  const Covisibilities covisibilities =
      computeWindowCovisibilities(window_frames, observed_by_frame);

  covis_t.stop();

  // ---------------------------------------------------------------------------
  // 1. Select tracklets using contiguous vectors.
  //
  // A tracklet may be shared by multiple qualifying edges incident to a frame.
  // Accumulate these tracklets first and deduplicate after processing all
  // edges.
  // ---------------------------------------------------------------------------

  dyno::FastUnorderedMap<dyno::FrameId, std::vector<dyno::TrackletId>>
      selected_tracklets_by_frame;

  using TrackletLastSeen =
      dyno::FastUnorderedMap<dyno::TrackletId, dyno::FrameId>;
  TrackletLastSeen last_seen;

  constexpr static size_t kMinSharedTracklets = 2;

  dyno::utils::ChronoTimingStats tracklet_t("vio_graph.opt.form_tracks");
  for (const auto& [frame_i, neighbours] : covisibilities) {
    for (const auto& [frame_j, shared_tracklets] : neighbours) {
      if (shared_tracklets.size() < kMinSharedTracklets) {
        continue;
      }

      auto& tracklets_i = selected_tracklets_by_frame[frame_i];
      auto& tracklets_j = selected_tracklets_by_frame[frame_j];

      // No hashing or uniqueness checks in this inner loop.
      tracklets_i.insert(tracklets_i.end(), shared_tracklets.begin(),
                         shared_tracklets.end());

      tracklets_j.insert(tracklets_j.end(), shared_tracklets.begin(),
                         shared_tracklets.end());
    }
  }

  // Deduplicate each frame's selected tracklets.
  // TODO: should not actually need to do this as we expect tracklets to be
  // unique from the map!
  for (auto& [frame_id, tracklets] : selected_tracklets_by_frame) {
    std::sort(tracklets.begin(), tracklets.end());

    tracklets.erase(std::unique(tracklets.begin(), tracklets.end()),
                    tracklets.end());
  }

  tracklet_t.stop();

  // ---------------------------------------------------------------------------
  // 2. Build the factor graph.
  // ---------------------------------------------------------------------------
  resetProblem();

  dyno::utils::ChronoTimingStats build_t("vio_graph.opt.build");

  gtsam::Values& values = getProblemValues();
  gtsam::NonlinearFactorGraph& graph = getProblemGraph();

  dyno::TrackletIds tracklets_with_update;
  dyno::FrameIds poses_with_update;

  using GenericFixedStereoFactor =
      gtsam::GenericFixedStereoFactor<gtsam::Pose3>;

  using GenericStereoFactor =
      gtsam::GenericStereoFactor<gtsam::Pose3, dyno::Landmark>;

  std::stringstream ss;
  ss << "VIO factor graph: ";

  std::vector<dyno::FrameId> frames_to_use;
  for (dyno::FrameId frame_id : frames_to_try) {
    auto selected_it = selected_tracklets_by_frame.find(frame_id);

    if (selected_it == selected_tracklets_by_frame.end() ||
        selected_it->second.empty()) {
      continue;
    }
    frames_to_use.push_back(frame_id);
  }

  // this handles the weirdly specific case that we only have 2 frames
  // with covisibilities (which either occurs right at the start or when we have
  // massive occlusion and we loose all tracks)
  // and since we only track by optical flow (no cross frame matching sadly)
  // we have very minimal constraints
  if (frames_to_use.size() < 3) {
    return;
  }

  // try and form IMU factors
  bool use_imu_factors = false;
  // std::unordered_map<dyno::FrameId, gtsam::NonlinearFactor::shared_ptr>
  // imu_factors; if(const auto imu_params = getImuConfig()) {
  //   use_imu_factors = true;
  //   for(size_t i = 1; i < frames_to_use.size(); i++) {
  //      const dyno::FrameId from_frame = frames_to_use[i - 1];
  //     const dyno::FrameId to_frame = frames_to_use[i];

  //     // Start with the IMU error stored at the frame immediately after
  //     // from_frame, which represents from_frame -> from_frame + 1.
  //     dyno::FrameId current_frame = from_frame + 1;

  //     const ViFrame::Ptr first_vi_frame = getFramePtr(current_frame);
  //     CHECK(first_vi_frame);

  //     const RelativePoseErrorBase::Ptr first_rel_pose =
  //         first_vi_frame->getRelativePose();
  //     CHECK(first_rel_pose);

  //     ImuError::Ptr imu_error =
  //         std::dynamic_pointer_cast<ImuError>(first_rel_pose);

  //     if (!imu_error) {
  //       LOG(WARNING) << "IMU config provided by relative error is not
  //       ImuError!"; imu_factors.clear(); use_imu_factors = false; break;
  //     }

  //     // copy to not effect original preintegraion
  //     ImuError::Ptr accumulated_imu_error =
  //     std::make_shared<ImuError>(*imu_error);
  //     CHECK_EQ(accumulated_imu_error->from(), from_frame);
  //     CHECK_EQ(accumulated_imu_error->to(), current_frame);

  //     // Accumulate subsequent IMU errors until reaching to_frame.
  //     while (current_frame < to_frame) {
  //       ++current_frame;

  //       const ViFrame::Ptr vi_frame = getFramePtr(current_frame);
  //       CHECK(vi_frame);

  //       const RelativePoseErrorBase::Ptr rel_pose =
  //           vi_frame->getRelativePose();
  //       CHECK(rel_pose);

  //       const ImuError::Ptr next_imu_error =
  //           std::dynamic_pointer_cast<ImuError>(rel_pose);

  //       if (!next_imu_error) {
  //         LOG(WARNING) << "Missing intermediate IMU error at frame "
  //                     << current_frame;
  //         imu_factors.clear();
  //         use_imu_factors = false;
  //         break;
  //       }

  //       CHECK_EQ(next_imu_error->from(), current_frame - 1);
  //       CHECK_EQ(next_imu_error->to(), current_frame);

  //       accumulated_imu_error->append(*next_imu_error);
  //     }

  //     // if (imu_factors.empty() && i > 1) {
  //     //   break;
  //     // }

  //     CHECK_EQ(accumulated_imu_error->from(), from_frame);
  //     CHECK_EQ(accumulated_imu_error->to(), to_frame);

  //     //TODO: CACHE!
  //     gtsam::CombinedImuFactor::shared_ptr imu_factor =
  //     boost::make_shared<gtsam::CombinedImuFactor>(
  //       gtsam::Symbol('x', from_frame),
  //       gtsam::Symbol('v', from_frame),
  //       gtsam::Symbol('x', to_frame),
  //       gtsam::Symbol('v', to_frame),
  //       gtsam::Symbol('b', from_frame),
  //       gtsam::Symbol('b', to_frame),
  //       accumulated_imu_error->getPim()
  //     );

  //     imu_factors[to_frame] = imu_factor;

  //     // Add the merged IMU factor.
  //     // imu_factors.push_back(imu_error);
  //     LOG(INFO) << "Generated IMU factor: " << accumulated_imu_error->from()
  //     << " -> " << accumulated_imu_error->to();
  //   }
  // }

  // very important frames_to_try  is in order!
  for (dyno::FrameId k0 : frames_to_use) {
    CHECK(poseExists(k0)) << k0;

    const gtsam::Symbol pose_sym('x', k0);
    // Each frame appears once in frames_to_use.
    // gtsam::Pose3 T_A_k0 = T_W_A_inv * getPose(k0)
    values.insert(pose_sym, getPose(k0));
    poses_with_update.push_back(k0);

    // if(use_imu_factors) {
    //   values.insert(gtsam::Symbol('v', k0), getVelocity(k0).linear);
    //   values.insert(gtsam::Symbol('b', k0), getVioState(k0).bias);

    //   if(k0 > frames_to_use.at(0)) {
    //     auto imu_factor = imu_factors[k0];
    //     graph.add(imu_factor);
    //   }
    // }

    auto selected_it = selected_tracklets_by_frame.find(k0);
    const auto& selected_tracklets = selected_it->second;
    ss << "k= " << k0 << " with n=" << selected_tracklets.size();

    for (dyno::TrackletId tracklet_id : selected_tracklets) {
      const auto lmk_node = observations_->getLandmark(tracklet_id);
      CHECK(lmk_node);

      const dyno::Landmark lmk_W = LandmarkMap::getLandmark(tracklet_id);

      auto [measurement, model] = lmk_node->getMeasurement(k0);
      model = dyno::factor_graph_tools::robustifyCauchy(cauchy_k_, model);

      if (only_states) {
        // Landmark is fixed; only the pose is optimised.
        graph.emplace_shared<GenericFixedStereoFactor>(
            measurement, model, pose_sym, lmk_W, K_stereo_);
      } else {
        // Insert each landmark variable only once.
        const gtsam::Symbol lmk_sym('l', tracklet_id);

        if (!values.exists(lmk_sym)) {
          values.insert(lmk_sym, lmk_W);
          tracklets_with_update.push_back(tracklet_id);
        }

        // TODO: cache?
        graph.emplace_shared<GenericStereoFactor>(measurement, model, pose_sym,
                                                  lmk_sym, K_stereo_);
      }
    }
  }

  VLOG(5) << ss.str();

  const dyno::FrameId anchor_frame = frames_to_use.front();

  // Observations from keyframes older than the window, with those poses held
  // fixed. They pin each refined landmark to where earlier keyframes saw it,
  // so the window cannot slide together with its landmarks.
  if (!only_states) {
    addOutsideObservations(anchor_frame, tracklets_with_update,
                           max_outside_observers_, values, graph);
  }

  const dyno::FrameId head_frame = frames_to_use.back();
  if (!frames_to_use.empty()) {
    CHECK(poseExists(anchor_frame)) << anchor_frame;
    const gtsam::Symbol anchor_sym('x', anchor_frame);

    gtsam::Pose3 T_W_A = getPose(anchor_frame);
    // The anchor may have no selected observations, so ensure its value exists.
    if (!values.exists(anchor_sym)) {
      values.insert(anchor_sym, T_W_A);
    }

    graph.addPrior<gtsam::Pose3>(
        anchor_sym, T_W_A, gtsam::noiseModel::Isotropic::Sigma(6u, 0.0001));
  }

  build_t.stop();

  gtsam::Values optimised_values;
  dyno::utils::ChronoTimingStats solve_t("vo_graph.opt.solve");
  dyno::NonlinearOptimizerSummary summary;
  try {
    summary = BaProblemInterface::optimize(optimised_values, 2);
  } catch (const gtsam::IndeterminantLinearSystemException& e) {
    // An under-constrained variable (typically a landmark whose observations
    // are all heavily down-weighted by the robust loss) makes the window
    // unsolvable. Skip this refinement and keep the current (frontend VO)
    // estimates rather than aborting the whole pipeline.
    LOG(WARNING) << "VIO BA at k=" << frame_id
                 << " skipped (only_states=" << only_states
                 << "): indeterminant system near "
                 << gtsam::DefaultKeyFormatter(e.nearbyVariable());
    return;
  }
  solve_t.stop();

  VLOG(10) << "VO Initial error: " << summary.initial_error << " final error "
           << summary.final_error << " time[s] "
           << summary.cumulative_time_in_seconds
           << " #iterations= " << summary.numIterations();

  dyno::utils::ChronoTimingStats recover_t("vio_graph.opt.recover");

  frames_affected.reserve(poses_with_update.size());
  // poses with update must be in order so the velocity update is correct
  // for (dyno::FrameId k0 : poses_with_update) {
  //   VLOG(15) << "Updating local VIO BA k=" << k0;
  //   gtsam::Symbol pose_sym('x', k0);
  //   gtsam::Pose3 T_W_k0_refined =
  //   optimised_values.at<gtsam::Pose3>(pose_sym); CHECK(stateExists(k0));

  //   LOG(INFO) << "k=" << k0 << " pose before " << getPose(k0) << " pose after
  //   " << T_W_k0_refined;

  //   setPose(k0, T_W_k0_refined);
  //   // since we dont have IMU!
  //   setVelocityFromPose(k0);

  //   frames_affected.push_back(k0);

  //   // if(k0 == anchor_frame) {
  //   //   LOG(INFO) << "T anchor after: " << T_W_k0_refined;
  //   // }
  // }

  // TODO: covariance from estimation!!!
  gtsam::SharedNoiseModel relative_noise_model =
      gtsam::noiseModel::Isotropic::Sigma(6u, 0.8);

  gtsam::SharedNoiseModel prior_noise_model =
      gtsam::noiseModel::Isotropic::Sigma(6u, 0.00001);

  // TODO: and now with IMU?
  //  must update velocity and BIAS!
  BaProblemInterface smooth_traj_problem;
  for (dyno::FrameId k0 = anchor_frame; k0 <= head_frame; k0++) {
    if (k0 > anchor_frame) {
      const ViFrame::Ptr vi_frame_k0 = getFramePtr(k0);
      // const Motion3ReferenceFrame& T_ij = vi_frame_k0->getRelativePose();
      const RelativePoseError::Ptr rel_pose = vi_frame_k0->getRelativePose();
      CHECK(rel_pose);

      const dyno::FrameId frame_i = rel_pose->from();
      // TODO: covariance from estimation!!
      smooth_traj_problem.addFactor(
          boost::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
              gtsam::Symbol('x', frame_i), gtsam::Symbol('x', k0),
              rel_pose->deltaXij(), relative_noise_model));
    }

    const gtsam::Symbol sym('x', k0);
    if (optimised_values.exists(sym)) {
      const gtsam::Pose3& X_W_k0_refined =
          optimised_values.at<gtsam::Pose3>(sym);
      smooth_traj_problem.addPrior<gtsam::Pose3>(sym, X_W_k0_refined,
                                                 prior_noise_model);
    }

    const gtsam::Pose3& X_W_k0 = getPose(k0);
    smooth_traj_problem.insert(sym, X_W_k0);
  }

  gtsam::Values optimised_traj;
  smooth_traj_problem.optimize(optimised_traj, 3);

  for (dyno::FrameId k0 = anchor_frame; k0 <= head_frame; k0++) {
    const gtsam::Pose3& X_W_k0_refined =
        optimised_traj.at<gtsam::Pose3>(gtsam::Symbol('x', k0));
    setPose(k0, X_W_k0_refined);
    // since we dont have IMU!
    setVelocityFromPose(k0);

    frames_affected.push_back(k0);
  }

  // LOG(INFO) << "Frames affected in VIO refinement: "
  //           << dyno::container_to_string(frames_affected);

  for (dyno::TrackletId id : tracklets_with_update) {
    gtsam::Symbol lmk_sym('l', id);
    gtsam::Point3 lmk_W = optimised_values.at<gtsam::Point3>(lmk_sym);
    setLandmark(id, lmk_W);
  }
}

}  // namespace dyno2
