#include "dynosam2/estimator/VioGraph.hpp"

#include <gflags/gflags.h>
#include <gtsam/linear/linearExceptions.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/nonlinear/DoglegOptimizer.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/StereoFactor.h>

#include <algorithm>
#include <functional>
#include <limits>

#include "dynosam2/frontend/Utils.hpp"
#include "dynosam_common/utils/TimingStats.hpp"
#include "dynosam_opt/FactorGraphTools.hpp"
#include "dynosam_opt/NonlinearOptimizer.hpp"
#include "dynosam_opt/factors/FixedStereoFactor.hpp"
#include "dynosam_sensors/RGBDCamera.hpp"

// Prototype parameters of the historical support view selection (map
// matching's reference keyframes, see VioGraph::pruneKeyframes)
DEFINE_bool(vio_matching_spatial_support_views, true,
            "Add spatial support views: keyframes older than the recent ones "
            "and near frame k in the keyframe spatial index");
DEFINE_double(vio_matching_spatial_radius, 5.0,
              "Spatial support views: largest distance (m) between the camera "
              "centres of frame k and a keyframe (also the voxel size)");
DEFINE_double(vio_matching_spatial_max_angle_deg, 45.0,
              "Spatial support views: largest angle (deg) between the optical "
              "axes of frame k and a keyframe");
DEFINE_int32(vio_matching_spatial_num_tested, 20,
             "Spatial support views: the nearest keyframes tested for "
             "visibility");
DEFINE_int32(vio_matching_spatial_max_views, 5,
             "Spatial support views: most keyframes added (M, the most "
             "visible of those tested)");

namespace dyno2 {

VioGraph::VioGraph(dyno::Camera::Ptr camera)
    : Base(camera), keyframe_index_(FLAGS_vio_matching_spatial_radius) {}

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
  if (stateByAge(frame_id, 1, previous_state)) {
    state.bias = previous_state->bias;
  } else {
    // first state: the bias reference starts at the configured initial bias
    state.bias = initial_bias_;
    bias_reference_.bias = initial_bias_;
    bias_reference_.timestamp = frame->timestamp;
  }

  return state;
}

Timestamp VioGraph::getTimestamp(dyno::FrameId frame_id) const {
  return this->state(frame_id).timestamp;
}

void VioGraph::setPose(dyno::FrameId frame_id, const gtsam::Pose3& pose) {
  const std::lock_guard<std::mutex> guard(mutex_);
  VioGraphState& state = this->state(frame_id);
  state.pose_W = pose;
  // keep the keyframe's position in the spatial index current (BA
  // write-back, full-graph sync)
  if (state.is_keyframe) {
    keyframe_index_.update(frame_id, pose);
  }
}

void VioGraph::setVelocity(dyno::FrameId frame_id,
                           const Velocity3& velocity_W) {
  this->state(frame_id).velocity_W = velocity_W;
}

void VioGraph::setBias(dyno::FrameId frame_id, const ImuError::Bias& bias) {
  this->state(frame_id).bias = bias;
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

const std::set<dyno::FrameId>& VioGraph::localKeyframes() const {
  return local_keyframes_;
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
  // Replace any existing contents; reserve (not resize) so that only real
  // landmarks are added
  map_points.clear();
  map_points.reserve(n);
  for (const auto& [id, lmk] : landmark_map) {
    map_points.push_back(MapPoint{lmk, dyno::background_label, id});
  }
  return map_points.size();
}

size_t VioGraph::getMapPoints(MapPoints& map_points) const { return 0; }

bool VioGraph::pruneKeyframes(size_t num_local_keyframes,
                              size_t num_recent_keyframes) {
  dyno::utils::ChronoTimingStats timer_t("vio_graph.prune_kf");
  if (local_keyframes_.empty() || num_local_keyframes == 0) {
    return false;
  }

  // 1. Local keyframes: the num_local_keyframes most recent. (Evicting by
  // shared tracks with the current frame was tried: no better tracking, and
  // an evicted keyframe newer than the window's anchor loses its observations
  // from the BA, see addOutsideObservations.)
  std::set<dyno::FrameId> local_keyframes = local_keyframes_;
  std::vector<dyno::FrameId> pruned_keyframes;
  while (local_keyframes.size() > num_local_keyframes) {
    pruned_keyframes.push_back(*local_keyframes.begin());
    local_keyframes.erase(local_keyframes.begin());
  }

  // IMU bias reference: the estimate of the newest keyframe leaving the
  // window (its bias was refined while it was in the window)
  if (usingImu() && !pruned_keyframes.empty()) {
    const VioGraphState& leaving_state = state(
        *std::max_element(pruned_keyframes.begin(), pruned_keyframes.end()));
    bias_reference_.bias = leaving_state.bias;
    bias_reference_.timestamp = leaving_state.timestamp;
  }

  // release image memory (only local keyframes keep images). Map matching
  // against an older keyframe uses its descriptors (computed when it was
  // made, kept by releaseImages)
  for (dyno::FrameId pruned_frame : pruned_keyframes) {
    getFramePtr(pruned_frame)->releaseImages();
  }

  // 2. Support views (historical support view selection): the local
  // keyframes, the recent support views (short-term re-association), then
  // the spatial support views (revisits). The spatial ones are only taken
  // from keyframes older than the recent range: recent keyframes are nearly
  // always the nearest (slow motion, frequent keyframes) and would otherwise
  // fill their slots
  dyno::utils::ChronoTimingStats score_t("vio_graph.prune_kf.visibility");
  // the most recent keyframes include the local ones (see the header)
  LOG_IF_EVERY_N(WARNING, num_recent_keyframes <= num_local_keyframes, 1000)
      << "num_recent_keyframes (" << num_recent_keyframes
      << ") <= num_local_keyframes (" << num_local_keyframes
      << "): no recent support views beyond the local keyframes will be "
         "selected";
  const gtsam::Pose3& X_W_k = getPose(currentFrameId());
  const std::vector<dyno::FrameId> recent_keyframes =
      mostRecentKeyframes(num_recent_keyframes);
  std::set<dyno::FrameId> support_views = local_keyframes;
  const std::set<dyno::FrameId> recent_views =
      selectRecentSupportViews(recent_keyframes, local_keyframes, X_W_k);
  support_views.insert(recent_views.begin(), recent_views.end());
  if (FLAGS_vio_matching_spatial_support_views) {
    const dyno::FrameId oldest_recent = recent_keyframes.empty()
                                            ? currentFrameId() + 1
                                            : recent_keyframes.front();
    const std::set<dyno::FrameId> spatial_views =
        selectSpatialSupportViews(X_W_k, oldest_recent);
    support_views.insert(spatial_views.begin(), spatial_views.end());
  }
  score_t.stop();

  // 3. the local keyframes and support views for the next frame
  local_keyframes_ = std::move(local_keyframes);
  support_views_ = std::move(support_views);
  VLOG(10) << "Keyframes at k=" << currentFrameId()
           << ": local=" << dyno::container_to_string(local_keyframes_)
           << " support views=" << dyno::container_to_string(support_views_);
  return true;

  // missing tracking...

  // VLOG(10) << "Beginning keyframe pruing: Initial set="
  //          << container_to_string(local_keyframes_);

  // // we still have a good number of keyframes
  // if (local_keyframes_.size() <= num_keyframes) {
  //   return false;
  // }

  // {
  //   // only compute if necessary
  //   utils::ChronoTimingStats t("vio_graph.prune_kf.compute_covis");
  //   computeCovisibilities();
  // }

  // utils::ChronoTimingStats t("vio_graph.prune_kf.loop");
  // while (local_keyframes_.size() > num_keyframes) {
  //   const FrameId current_keyframe_id = currentKeyframeId();
  //   const FrameId current_frame_id = currentFrameId();

  //   auto min_it = local_keyframes_.end();
  //   int min_obs = std::numeric_limits<int>::max();

  //   for (auto it = local_keyframes_.begin(); it != local_keyframes_.end();
  //   ++it) {
  //     const FrameId keyframe = *it;

  //     const int coObs = std::max(covisibilities(current_frame_id, keyframe),
  //                                covisibilities(current_keyframe_id,
  //                                keyframe));

  //     // Preserve the oldest keyframe if it has sufficient covisibility.
  //     if (keyframe == *local_keyframes_.begin() && coObs >= 2) {
  //       continue;
  //     }

  //     if (coObs < min_obs) {
  //       min_obs = coObs;
  //       min_it = it;
  //     }
  //   }

  //   // Fall back to the oldest keyframe if every candidate was skipped.
  //   if (min_it == local_keyframes_.end()) {
  //     min_it = local_keyframes_.begin();
  //   }

  //   local_keyframes_.erase(min_it);
  // }

  // VLOG(10) << "After keyframe pruing: " <<
  // container_to_string(local_keyframes_); return true;
}

std::vector<dyno::FrameId> VioGraph::mostRecentKeyframes(
    size_t num_keyframes) const {
  // (keyframe_history_ is ordered, oldest first)
  const size_t num_history = keyframe_history_.size();
  const size_t first =
      num_history > num_keyframes ? num_history - num_keyframes : 0;
  return std::vector<dyno::FrameId>(keyframe_history_.begin() + first,
                                    keyframe_history_.end());
}

std::set<dyno::FrameId> VioGraph::selectRecentSupportViews(
    const std::vector<dyno::FrameId>& recent_keyframes,
    const std::set<dyno::FrameId>& local_keyframes,
    const gtsam::Pose3& X_W_k) const {
  // the recent keyframes that are not local and have enough landmarks in view
  const gtsam::Pose3 X_C_W = X_W_k.inverse();
  std::set<dyno::FrameId> views;
  for (const dyno::FrameId keyframe_id : recent_keyframes) {
    if (local_keyframes.count(keyframe_id) == 0 &&
        keyframeVisibility(keyframe_id, X_C_W) >= kMinVisibleLandmarks) {
      views.insert(keyframe_id);
    }
  }
  return views;
}

std::set<dyno::FrameId> VioGraph::selectSpatialSupportViews(
    const gtsam::Pose3& X_W_k, dyno::FrameId older_than) const {
  // 1. keyframes near frame k (position and viewing direction), older than
  // older_than
  const double cos_max_angle =
      std::cos(FLAGS_vio_matching_spatial_max_angle_deg * M_PI / 180.0);
  std::vector<KeyframeSpatialIndex::Hit> hits;
  keyframe_index_.query(X_W_k, FLAGS_vio_matching_spatial_radius, cos_max_angle,
                        hits);
  const size_t num_near = hits.size();
  hits.erase(std::remove_if(hits.begin(), hits.end(),
                            [&](const KeyframeSpatialIndex::Hit& hit) {
                              return hit.keyframe_id >= older_than;
                            }),
             hits.end());
  const size_t num_older = hits.size();

  // 2. the nearest num_tested (visibility is the expensive test)
  const size_t num_tested = std::min(
      hits.size(),
      static_cast<size_t>(std::max(FLAGS_vio_matching_spatial_num_tested, 0)));
  const auto by_distance = [](const KeyframeSpatialIndex::Hit& a,
                              const KeyframeSpatialIndex::Hit& b) {
    return a.distance < b.distance;
  };
  std::nth_element(hits.begin(), hits.begin() + num_tested, hits.end(),
                   by_distance);
  hits.resize(num_tested);

  // 3. visibility of the tested keyframes' landmarks in frame k; keep the
  // most visible max_views with enough in view
  const gtsam::Pose3 X_C_W = X_W_k.inverse();
  std::vector<std::pair<size_t, dyno::FrameId>> visible;
  visible.reserve(hits.size());
  for (const KeyframeSpatialIndex::Hit& hit : hits) {
    const size_t num_visible = keyframeVisibility(hit.keyframe_id, X_C_W);
    if (num_visible >= kMinVisibleLandmarks) {
      visible.emplace_back(num_visible, hit.keyframe_id);
    }
  }
  const size_t num_views = std::min(
      visible.size(),
      static_cast<size_t>(std::max(FLAGS_vio_matching_spatial_max_views, 0)));
  std::partial_sort(visible.begin(), visible.begin() + num_views, visible.end(),
                    std::greater<>());
  std::set<dyno::FrameId> views;
  for (size_t i = 0; i < num_views; i++) {
    views.insert(visible[i].second);
  }
  VLOG(10) << "Spatial support views at k=" << currentFrameId() << ": "
           << num_near << " near (" << num_older << " older than kf "
           << older_than << "), " << hits.size() << " tested, "
           << visible.size() << " visible, added "
           << dyno::container_to_string(views);
  return views;
}

size_t VioGraph::keyframeVisibility(dyno::FrameId keyframe_id,
                                    const gtsam::Pose3& X_C_W) const {
  constexpr double kMinDepth = 0.2;
  const ViFrame::Ptr keyframe = getFramePtr(keyframe_id);
  if (!keyframe) {
    return 0;
  }
  const LandmarkMap& landmark_map = this->asLandmarkMap();
  size_t visible = 0;
  for (const dyno::TrackletId tracklet_id : keyframe->ids) {
    dyno::Landmark m_W;
    if (!landmark_map.getLandmark(tracklet_id, m_W)) {
      continue;
    }
    const gtsam::Point3 m_C = X_C_W * m_W;
    if (m_C.z() <= kMinDepth) {
      continue;
    }
    dyno::Keypoint projected;
    camera_->project(m_C, &projected);
    if (camera_->isKeypointContained(projected)) {
      visible++;
    }
  }
  return visible;
}

bool VioGraph::setKeyframe(dyno::FrameId id, bool is_keyframe) {
  CHECK(is_keyframe);
  local_keyframes_.insert(id);
  if (keyframe_history_.empty() || keyframe_history_.back() < id) {
    keyframe_history_.push_back(id);
  }

  // state should exist!
  VioGraphState& state = states_.at(id);
  state.is_keyframe = true;
  keyframe_index_.insert(id, state.pose_W);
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

gtsam::SharedNoiseModel VioGraphEstimator::fixedPoseNoise(
    const gtsam::Pose3& X_W) const {
  constexpr double kFixedSigma = 0.0001;
  // Without an IMU the pose fixes all 6 degrees of freedom (the gauge)
  if (!usingImu()) {
    return gtsam::noiseModel::Isotropic::Sigma(6u, kFixedSigma);
  }

  // With an IMU only yaw and position are the gauge: roll and pitch are
  // observable from gravity, so they get a weak prior and the IMU factors can
  // correct visual tilt drift. Rotation sigmas are given about W's axes, where
  // y is the gravity (yaw) axis (OpenCV convention, y down)
  const gtsam::Vector3 rot_sigmas_W(prior_tilt_sigma_, kFixedSigma,
                                    prior_tilt_sigma_);
  const gtsam::Matrix3 rot_cov_W =
      rot_sigmas_W.array().square().matrix().asDiagonal();

  // GTSAM's Pose3 prior measures the rotation error in the body frame:
  // xi_W = R_W_body * xi_body, so cov_body = R^T * cov_W * R
  const gtsam::Matrix3 R_W_body = X_W.rotation().matrix();
  gtsam::Matrix6 cov = gtsam::Matrix6::Zero();
  cov.block<3, 3>(0, 0) = R_W_body.transpose() * rot_cov_W * R_W_body;
  cov.block<3, 3>(3, 3) =
      kFixedSigma * kFixedSigma * gtsam::Matrix3::Identity();
  return gtsam::noiseModel::Gaussian::Covariance(cov);
}

ImuError::Ptr VioGraph::mergedImuError(dyno::FrameId frame_a,
                                       dyno::FrameId frame_b) const {
  CHECK_LT(frame_a, frame_b);
  ImuError::Ptr merged;
  for (dyno::FrameId k = frame_a + 1; k <= frame_b; k++) {
    // each frame k holds its own interval k-1 -> k
    const ViFrame::Ptr vi_frame = getFramePtr(k);
    const ImuError::Ptr imu_error =
        vi_frame ? vi_frame->getImuError() : nullptr;
    if (!imu_error) {
      return nullptr;
    }
    CHECK_EQ(imu_error->from(), k - 1);

    // copy the first interval so the frame's own preintegration is unchanged
    if (!merged) {
      merged = std::make_shared<ImuError>(*imu_error);
    } else {
      merged->append(*imu_error);
    }
  }
  CHECK_EQ(merged->from(), frame_a);
  CHECK_EQ(merged->to(), frame_b);
  return merged;
}

void VioGraphEstimator::addImuFactors(
    const std::vector<dyno::FrameId>& frames, gtsam::Values& values,
    gtsam::NonlinearFactorGraph& graph) const {
  const auto v_sym = [](dyno::FrameId k) { return gtsam::Symbol('v', k); };
  const auto b_sym = [](dyno::FrameId k) { return gtsam::Symbol('b', k); };

  // Weak priors holding a frame's velocity and bias near their estimates
  // (approximate marginalisation of the information that left the window)
  const auto velocity_prior_noise =
      gtsam::noiseModel::Isotropic::Sigma(3u, prior_velocity_sigma_);
  // Bias prior: centred on the bias reference (the estimate of the newest
  // keyframe that has left the window, see pruneKeyframes), with the random
  // walk accrued since then: sigma = random_walk * sqrt(t_k - t_reference).
  // The reference only changes when a keyframe leaves the window, so a solve
  // cannot re-centre the prior on its own estimate. Re-centring every solve
  // (as before) let the bias move a little at every frame under any
  // consistent pull (e.g. visual tilt vs gravity), an effective random walk
  // far larger than the IMU's, and the bias ran away. The full smoother can
  // later supply the reference instead (no marginalisation in the window).
  const auto imu_params = getImuConfig();
  CHECK(imu_params);
  const auto bias_prior_noise = [&](dyno::FrameId k) {
    const double dt =
        std::max(getVioState(k).timestamp - bias_reference_.timestamp, 1e-3);
    const double acc_sigma =
        std::sqrt(imu_params->biasAccCovariance(0, 0) * dt);
    const double gyro_sigma =
        std::sqrt(imu_params->biasOmegaCovariance(0, 0) * dt);
    return gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector6() << gtsam::Vector3::Constant(acc_sigma),
         gtsam::Vector3::Constant(gyro_sigma))
            .finished());
  };
  const auto add_velocity_bias_priors = [&](dyno::FrameId k) {
    const VioGraphState& vio_state = getVioState(k);
    graph.addPrior<gtsam::Vector3>(v_sym(k), vio_state.velocity_W.linear,
                                   velocity_prior_noise);
    graph.addPrior<ImuError::Bias>(b_sym(k), bias_reference_.bias,
                                   bias_prior_noise(k));
  };

  // Velocity and bias variables at every window frame
  for (dyno::FrameId k : frames) {
    const VioGraphState& vio_state = getVioState(k);
    values.insert(v_sym(k), vio_state.velocity_W.linear);
    values.insert(b_sym(k), vio_state.bias);
  }

  // Oldest frame: its pose is fixed by the anchor prior; velocity and bias
  // get weak priors so the window can still correct them
  add_velocity_bias_priors(frames.front());

  // One IMU factor between each pair of consecutive window frames, from the
  // frames' preintegrations merged over the frames in between
  for (size_t i = 1; i < frames.size(); i++) {
    const dyno::FrameId frame_a = frames[i - 1];
    const dyno::FrameId frame_b = frames[i];

    const ImuError::Ptr imu_error = mergedImuError(frame_a, frame_b);
    if (!imu_error) {
      // no IMU link: keep frame_b's velocity and bias determined
      LOG(WARNING) << "No IMU measurements between window frames " << frame_a
                   << " and " << frame_b << ": no IMU factor";
      add_velocity_bias_priors(frame_b);
      continue;
    }

    graph.emplace_shared<gtsam::CombinedImuFactor>(
        gtsam::Symbol('x', frame_a), v_sym(frame_a),
        gtsam::Symbol('x', frame_b), v_sym(frame_b), b_sym(frame_a),
        b_sym(frame_b), imu_error->getPim());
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
  // triangulated from. local_keyframes_ is pruned to num_static_keyframes only
  // after this BA, so when k is a new keyframe it is already in
  // local_keyframes_ and the window holds num_static_keyframes older keyframes,
  // k-1 and k.
  const std::set<dyno::FrameId>& keyframes = local_keyframes_;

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

  // IMU path: velocity and bias are also variables at every window frame,
  // linked by preintegrated IMU factors (addImuFactors). Without an IMU the
  // BA has only poses and landmarks.
  const bool use_imu_factors = usingImu();

  // very important frames_to_try  is in order!
  for (dyno::FrameId k0 : frames_to_use) {
    CHECK(poseExists(k0)) << k0;

    const gtsam::Symbol pose_sym('x', k0);
    // Each frame appears once in frames_to_use.
    // gtsam::Pose3 T_A_k0 = T_W_A_inv * getPose(k0)
    values.insert(pose_sym, getPose(k0));
    poses_with_update.push_back(k0);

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

    graph.addPrior<gtsam::Pose3>(anchor_sym, T_W_A, fixedPoseNoise(T_W_A));
  }

  if (use_imu_factors) {
    addImuFactors(frames_to_use, values, graph);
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
  // IMU path: bias of the window frames comes from the BA (their velocity
  // too: passed to the trajectory recovery as corrected velocities)
  if (use_imu_factors) {
    for (dyno::FrameId k0 : frames_to_use) {
      state(k0).bias =
          optimised_values.at<ImuError::Bias>(gtsam::Symbol('b', k0));
    }
  }

  // Recover every frame from the anchor to the head: the window frames take
  // their BA pose, the regular frames between them are carried along
  // (current, pre-BA, estimates as the trajectory)
  const TrajectoryRecovery::Result recovered = trajectory_recovery_->recover(
      trajectory(anchor_frame, head_frame),
      windowCorrections(frames_to_use, optimised_values, use_imu_factors));
  for (const auto& entry : recovered) {
    setPose(entry.frame_id, entry.data.pose);
    setVelocity(entry.frame_id, entry.data.velocity);
    frames_affected.push_back(entry.frame_id);
  }

  for (dyno::TrackletId id : tracklets_with_update) {
    gtsam::Symbol lmk_sym('l', id);
    gtsam::Point3 lmk_W = optimised_values.at<gtsam::Point3>(lmk_sym);
    setLandmark(id, lmk_W);
  }
}

TrajectoryRecovery::AbsRelPoseTrajectory VioGraph::trajectory(
    dyno::FrameId first_frame, dyno::FrameId last_frame) {
  TrajectoryRecovery::AbsRelPoseTrajectory trajectory;
  for (dyno::FrameId k0 = first_frame; k0 <= last_frame; k0++) {
    const VioGraphState& vio_state = state(k0);
    TrajectoryRecovery::AbsRelPose abs_rel_pose;
    abs_rel_pose.X_W = getPose(k0);
    abs_rel_pose.v_W = vio_state.velocity_W;
    // frontend relative pose T_ij into k0, expressed in i (none for the
    // system's first frame; unused for the range's first frame)
    if (const RelativePoseError::Ptr rel_pose =
            getFramePtr(k0)->getRelativePose()) {
      abs_rel_pose.relative.emplace(rel_pose->deltaXij(),
                                    dyno::ReferenceFrame::LOCAL,
                                    rel_pose->from(), k0);
    }
    trajectory.insert(k0, vio_state.timestamp, abs_rel_pose);
  }
  return trajectory;
}

TrajectoryRecovery::Corrections VioGraphEstimator::windowCorrections(
    const std::vector<dyno::FrameId>& window_frames,
    const gtsam::Values& optimised_values, bool use_imu_factors) {
  // the window frames' BA poses, and on the IMU path their BA velocities
  // (the angular part is not estimated: kept as it is)
  TrajectoryRecovery::Corrections corrections;
  for (dyno::FrameId k0 : window_frames) {
    corrections.poses[k0] =
        optimised_values.at<gtsam::Pose3>(gtsam::Symbol('x', k0));
    const gtsam::Symbol velocity_sym('v', k0);
    if (use_imu_factors && optimised_values.exists(velocity_sym)) {
      Velocity3 v_W = state(k0).velocity_W;
      v_W.linear = optimised_values.at<gtsam::Vector3>(velocity_sym);
      corrections.velocities[k0] = v_W;
    }
  }
  return corrections;
}

}  // namespace dyno2
