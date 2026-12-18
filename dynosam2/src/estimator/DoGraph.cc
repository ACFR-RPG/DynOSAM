#include "dynosam2/estimator/DoGraph.hpp"

#include <gtsam/linear/linearExceptions.h>
#include <gtsam/nonlinear/DoglegOptimizer.h>

#include <algorithm>

#include "dynosam2/frontend/Utils.hpp"
#include "dynosam_common/Exceptions.hpp"
#include "dynosam_common/Transforms.hpp"
#include "dynosam_common/utils/TimingStats.hpp"
#include "dynosam_opt/FactorGraphTools.hpp"
#include "dynosam_opt/NonlinearOptimizer.hpp"
#include "dynosam_opt/Symbols.hpp"
#include "dynosam_opt/factors/HybridFormulationFactors.hpp"
#include "dynosam_sensors/Camera.hpp"
#include "dynosam_sensors/RGBDCamera.hpp"

namespace dyno2 {

DoGraph::DoGraph(dyno::Camera::Ptr camera, dyno::ObjectId object_id)
    : Base(camera), object_id_(object_id) {}

FrameId DoGraph::initaliseFrame(DoFrame::Ptr frame) {
  const dyno::TemporalObjectId id = frame->temporalObjectId();
  CHECK(!frames_.exists(id)) << id;
  frames_[id] = frame;
  return id.frame_id;
}

void DoGraph::initalizeNewAnchorState(DoFrame::Ptr do_frame,
                                      const gtsam::Pose3& L) {
  const dyno::FrameId frame_id = maybeInitaliseFrame(do_frame);
  // update anchor point we are estimating relative to!
  DOGraphState& state = this->state(frame_id);
  state.timestamp = do_frame->timestamp;
  state.L_W_k = L;
  state.keyframe_status = dyno::DoKeyframeType::AnchorKeyFrame;
  state.H_W_KF_k = dyno::Motion3ReferenceFrame(gtsam::Pose3::Identity(),
                                               dyno::ReferenceFrame::GLOBAL,
                                               frame_id, frame_id);

  // release image data for active keyframes

  // reset active keyframes so there is no overlap in the estimator
  // and forces new keyframes at the start
  active_keyframes_.clear();
  active_keyframes_.insert(frame_id);

  // clear image memory for this in windowed keyframe
  // we should have already cleared the memory in older (active) keyframes
  // by releasing memory everytime we set a new Regular keyframe
  for (size_t k = 0; k < windowed_keyframes_.size(); k++) {
    getFramePtr(windowed_keyframes_[k])->releaseImages();
  }

  windowed_keyframes_.clear();
  windowed_keyframes_.push(frame_id);

  // clear the map
  // what about when we synchronize from the backend?
  this->clearLandmarks();
}

// J is current frame
void DoGraph::initalizeStatesPropogate(
    DoFrame::Ptr do_frame_j, const dyno::Motion3ReferenceFrame& G_i_ij,
    const gtsam::Pose3 X_W_j, const gtsam::Pose3 X_W_i) {
  const dyno::FrameId frame_j = initaliseFrame(do_frame_j);
  // state i
  const DOGraphState& last_state = lastState();
  const dyno::FrameId frame_i = last_state.frameId();
  CHECK_EQ(frame_i, G_i_ij.from());
  CHECK_EQ(frame_i, last_state.H_W_KF_k.to());

  // TODO: add links between motions!
  const gtsam::Pose3 H_W_ij_pose = X_W_j * G_i_ij * X_W_i.inverse();

  const dyno::Motion3ReferenceFrame H_W_ij(
      H_W_ij_pose, dyno::ReferenceFrame::GLOBAL, frame_i, frame_j);

  gtsam::Pose3 L_W_j = H_W_ij->compose(last_state.L_W_k);

  // in effect we dont use A_KF for anything except when we compute it for
  // optimisation store everything as pose!
  CHECK(!stateExists(frame_j));
  DOGraphState& state = this->state(frame_j);
  state.timestamp = do_frame_j->timestamp;
  state.L_W_k = L_W_j;
  // propogate using the frame-to-frame motion to construct a motion chain
  // from the anchor frame to the current frame
  gtsam::Pose3 H_W_KF_k = H_W_ij.estimate() * last_state.H_W_KF_k.estimate();

  state.H_W_KF_k =
      dyno::Motion3ReferenceFrame(H_W_KF_k, dyno::ReferenceFrame::GLOBAL,
                                  last_state.H_W_KF_k.from(), frame_j);
}

void DoGraph::setRegularKeyframe(dyno::FrameId frame_id) {
  active_keyframes_.insert(frame_id);
  auto maybe_removed = windowed_keyframes_.push(frame_id);
  if (maybe_removed) {
    // clear image memory
    getFramePtr(maybe_removed.value())->releaseImages();
  }

  DOGraphState& state = this->state(frame_id);
  // check that state is not an anchor keyframe
  //  warn if so
  if (state.keyframe_status == dyno::DoKeyframeType::AnchorKeyFrame) {
    LOG(WARNING) << "Regular keyframe requested but object is already an "
                    "AnchorKeyframe!";
    return;
  }
  state.keyframe_status = dyno::DoKeyframeType::RegularKeyFrame;
}

bool DoGraph::getMapPoint(dyno::TrackletId id, dyno::FrameId frame_id,
                          MapPoint& map_point) const {
  dyno::Landmark lmk_L;
  if (!this->getLandmark(id, lmk_L)) {
    return false;
  }

  const gtsam::Pose3 L_W_k = getPose(frame_id);
  const dyno::Landmark lmk_W_k = L_W_k * lmk_L;
  map_point = MapPoint{lmk_W_k, object_id_, id};
  return true;
}

size_t DoGraph::getMapPoints(dyno::FrameId frame_id,
                             MapPointVector& map_points) const {
  const gtsam::Pose3& L_W_k = getPose(frame_id);
  const LandmarkMap& landmark_map = this->asLandmarkMap();
  const size_t n = landmark_map.numLandmarks();
  // Replace any existing contents; reserve (not resize) so that only real
  // landmarks are added
  map_points.clear();
  map_points.reserve(n);
  for (const auto& [id, lmk_L] : landmark_map) {
    const dyno::Landmark lmk_W_k = L_W_k * lmk_L;
    map_points.push_back(MapPoint{lmk_W_k, object_id_, id});
  }
  return map_points.size();
}

const dyno::Motion3ReferenceFrame& DoGraph::keyframeMotion(
    dyno::FrameId frame_id) const {
  return states_.at(frame_id).H_W_KF_k;
}

dyno::DoKeyframeType DoGraph::keyframeStatus(dyno::FrameId frame_id) const {
  return states_.at(frame_id).keyframe_status;
}

const gtsam::Pose3& DoGraph::anchorPose(dyno::FrameId frame_id) const {
  const dyno::FrameId anchor = states_.at(frame_id).anchorFrameId();
  return getPose(anchor);
}

const gtsam::Pose3& DoGraph::getPose(dyno::FrameId frame_id) const {
  return states_.at(frame_id).L_W_k;
}

dyno::Motion3ReferenceFrame DoGraph::getMotion(dyno::FrameId frame_id) const {
  const DOGraphState& current_state = states_.at(frame_id);
  const DOGraphState* previous_state = previousStateInSegment(frame_id);
  // anchor keyframe: no motion of one object frame into it
  if (!previous_state) {
    return dyno::Motion3ReferenceFrame(gtsam::Pose3::Identity(),
                                       dyno::ReferenceFrame::GLOBAL, frame_id,
                                       frame_id);
  }

  // H_W_km1_k = L_W_k * L_W_km1^-1
  const gtsam::Pose3 H_W_km1_k =
      current_state.L_W_k * previous_state->L_W_k.inverse();
  return dyno::Motion3ReferenceFrame(H_W_km1_k, dyno::ReferenceFrame::GLOBAL,
                                     previous_state->frameId(), frame_id);
}

void DoGraph::getMap(gtsam::Point3Vector& m_L) const {
  m_L.clear();
  m_L.reserve(numLandmarks());
  for (const auto& [tracklet_id, m] : asLandmarkMap()) {
    m_L.push_back(m);
  }
}

bool DoGraph::getBodyVelocity(dyno::FrameId frame_id, Velocity3& velocity_L,
                              size_t span) const {
  // the state at k and the object's previous state in the same object frame
  if (!stateExists(frame_id)) {
    return false;
  }
  const DOGraphState* previous_state = previousStateInSegment(frame_id);
  if (!previous_state) {
    return false;
  }
  const DOGraphState& current_state = states_.at(frame_id);

  // go further back, up to span states, staying in k's anchor segment
  const dyno::FrameId anchor = current_state.anchorFrameId();
  for (size_t age = 2; age <= span; ++age) {
    const DOGraphState* earlier{nullptr};
    if (!stateByAge(frame_id, age, earlier) || earlier->frameId() < anchor) {
      break;
    }
    previous_state = earlier;
  }

  // constant twist from the previous pose to this one, over their time gap
  velocity_L =
      computeBodyVelocity(previous_state->L_W_k, current_state.L_W_k,
                          current_state.timestamp - previous_state->timestamp);
  return true;
}

const DOGraphState* DoGraph::previousStateInSegment(
    dyno::FrameId frame_id) const {
  const DOGraphState* previous_state{nullptr};
  if (!stateByAge(frame_id, 1, previous_state)) {
    return nullptr;
  }
  // both poses must be of the same object frame L: k is not an anchor
  // keyframe (where L is redefined as a new centroid) and the previous state
  // is not before k's anchor
  const dyno::FrameId anchor = states_.at(frame_id).anchorFrameId();
  if (anchor == frame_id || previous_state->frameId() < anchor) {
    return nullptr;
  }
  return previous_state;
}

Timestamp DoGraph::getTimestamp(dyno::FrameId frame_id) const {
  return this->state(frame_id).timestamp;
}

size_t DoGraph::removeOutliersByDetection(
    const VioGraph& vio_graph, dyno::TrackletIds* removed_landmarks,
    std::vector<dyno::KeypointIdentifier>* removed_measurements) {
  struct ReprojectionStats {
    // Geometric validity
    size_t num_behind_camera{0};

    // Object association
    size_t num_in_front{0};
    size_t num_outside_mask{0};

    // Reprojection consistency
    size_t num_valid_projections{0};
    size_t num_bad_reprojections{0};

    double total_repr_error{0.0};

    std::vector<dyno::FrameId> bad_measurements;
  };

  std::unordered_map<dyno::TrackletId, ReprojectionStats> stats;
  // iterate over windowed frames (which are last N keyframes and check
  // reprojection errors)
  for (size_t i = 0; i < windowed_keyframes_.size(); i++) {
    const dyno::FrameId fid = windowed_keyframes_[i];
    const DoFrame::Ptr do_frame_k0 = this->getFramePtr(fid);

    cv::Mat object_mask;
    if (!do_frame_k0->getObjectMask(object_mask)) {
      continue;
    }
    const BoundsChecker bounds_checker(object_mask);

    const gtsam::Pose3 X_W_k_inv = vio_graph.getPose(fid).inverse();

    const auto frame_node = observations_->getFrame(fid);
    if (!frame_node) {
      // not entirely sure why this would happen!
      continue;
    }

    // get all observations for this node
    // these are held as a vector of <lmk node, stereo measurement> pairs
    const auto measurements = frame_node->dynamicMeasurements(object_id_);
    for (const auto& [lmk_node, z] : measurements) {
      const dyno::TrackletId tid = lmk_node->trackletId();

      MapPoint map_point;
      if (!getMapPoint(tid, fid, map_point)) {
        // not yet in the map
        continue;
      }

      ReprojectionStats& repr_stats = stats[tid];

      const gtsam::Point3 p_C = X_W_k_inv * map_point.p_W;
      // Behind camera: don't include in either statistic.
      if (p_C.z() <= 0.0) {
        ++repr_stats.num_behind_camera;
        continue;
      }

      ++repr_stats.num_in_front;

      gtsam::Point2 z_proj;
      camera_->project(p_C, &z_proj);

      // Mask consistency.
      if (!bounds_checker(z_proj, object_id_)) {
        ++repr_stats.num_outside_mask;
      }

      // Reprojection consistency.
      const gtsam::Point2 z_measure = z.measurement().point2();

      const double repr_error = (z_proj - z_measure).norm();

      ++repr_stats.num_valid_projections;
      repr_stats.total_repr_error += repr_error;

      if (repr_error > 3.0) {
        ++repr_stats.num_bad_reprojections;
        repr_stats.bad_measurements.push_back(fid);
      }
    }
  }

  size_t num_removed{0};
  // average reprojection error across observed keyframes
  double map_repr_error{0.0};

  static constexpr size_t kMinObservations = 3;
  static constexpr double kMaxOutsideMaskRatio = 0.4;
  static constexpr double kMaxBadReprojectionRatio = 0.4;

  for (const auto& [tid, repr_stat] : stats) {
    // const double repr_error = repr_stat.total_repr_error / num_seen;

    bool remove_landmark = false;
    if (repr_stat.num_in_front >= kMinObservations) {
      const double mask_ratio =
          static_cast<double>(repr_stat.num_outside_mask) /
          static_cast<double>(repr_stat.num_in_front);

      if (mask_ratio > kMaxOutsideMaskRatio) {
        remove_landmark = true;
      }
    }

    if (!remove_landmark &&
        repr_stat.num_valid_projections >= kMinObservations) {
      const double bad_repr_ratio =
          static_cast<double>(repr_stat.num_bad_reprojections) /
          static_cast<double>(repr_stat.num_valid_projections);

      if (bad_repr_ratio > kMaxBadReprojectionRatio) {
        remove_landmark = true;
      }
    }

    if (remove_landmark) {
      observations_->removeLandmark(tid);
      this->removeLandmark(tid);
      ++num_removed;
      if (removed_landmarks) {
        removed_landmarks->push_back(tid);
      }
      continue;
    }

    // Otherwise, remove only individual bad measurements.
    auto lmk_node = observations_->getLandmark(tid);
    for (const auto fid : repr_stat.bad_measurements) {
      lmk_node->remove(fid);
      if (removed_measurements) {
        removed_measurements->emplace_back(fid, tid, object_id_);
      }
    }

    // if we happen to have removed all measurements remove the landmark!
    if (lmk_node->numObservations() == 0) {
      this->removeLandmark(tid);
      ++num_removed;
      if (removed_landmarks) {
        removed_landmarks->push_back(tid);
      }
    }

    // const double num_seen = static_cast<double>(repr_stat.seen.size());
    // CHECK_GT(num_seen, 0);

    // const double repr_error = repr_stat.total_repr_error / num_seen;
    // map_repr_error += repr_error;

    // const double num_outside_mask =
    // static_cast<double>(repr_stat.num_outside_mask); if(num_outside_mask > 0)
    // {
    //   const double ratio_outside = num_outside_mask/num_seen;
    //   LOG(INFO) << tid << " outside ratio: " << ratio_outside;

    //   // most were outside the reprojectin!
    //   if(ratio_outside > 0.4) {
    //     observations_->removeLandmark(tid);
    //     this->removeLandmark(tid);
    //     ++num_removed;
    //   }

    // }
  }
  map_repr_error /= (double)stats.size();

  // TODO: does not EVER seem to be occuring!?
  // TODO:
  VLOG(30) << "Removed " << num_removed << " map points from object "
           << object_id_ << " with total repr " << map_repr_error;

  return num_removed;
}

FrameId DoGraph::maybeInitaliseFrame(DoFrame::Ptr frame) {
  const dyno::TemporalObjectId toi = frame->temporalObjectId();

  if (toi.objectId() != object_id_) {
    DYNO_THROW_MSG(dyno::DynosamException)
        << "Attempt to add DoFrame at " << toi
        << " but existing object id and incoming frame do not match!";
    throw;
  }

  auto it = frames_.find(toi);
  if (it == frames_.end()) {
    frames_[toi] = frame;
  } else {
    // incoming is not the same (by pointer!) as the stored one!
    if (frame != it->second) {
      DYNO_THROW_MSG(dyno::DynosamException)
          << "Attempt to add DoFrame at " << toi
          << " but existing frame and incoming frame do not match!";
      throw;
    }
  }
  return toi.frameId();
}

bool isValidRotation(const gtsam::Pose3& pose, double tolerance = 1e-6) {
  const auto& R = pose.rotation().matrix();

  return R.allFinite() &&
         (R.transpose() * R - Eigen::Matrix3d::Identity()).norm() < tolerance &&
         std::abs(R.determinant() - 1.0) < tolerance;
}

void DoGraphEstimator::optimize(dyno::FrameId frame_id,
                                const VioGraph& vi_graph,
                                std::vector<dyno::FrameId>& frames_affected,
                                size_t keyframes_to_include) {
  if (active_keyframes_.empty()) {
    VLOG(10) << "Cannot optimize for Dynamic object: no active keyframes!";
    return;
  }

  // keyframes to include is how far back to go when doing the optimization
  auto collectKeyframesToInclude = [&](size_t N) -> std::set<dyno::FrameId> {
    const size_t count = std::min(N, active_keyframes_.size());

    std::set<dyno::FrameId> result;

    auto it = active_keyframes_.rbegin();
    for (size_t i = 0; i < count; ++i, ++it) {
      result.insert(*it);
    }
    return result;
  };

  const std::set<dyno::FrameId> keyframes_to_use =
      collectKeyframesToInclude(keyframes_to_include);
  LOG(INFO) << "active keyframes "
            << dyno::container_to_string(keyframes_to_use);
  // try adding the most recent 3 frames as well (so we can add a motion
  // constraint)
  std::set<dyno::FrameId> frames_to_try = keyframes_to_use;
  const dyno::FrameId first_kf = *keyframes_to_use.begin();
  frames_to_try.insert(frame_id);
  // TODO: dont run if frames < 1 (ie frame_id - 1 overlfloaf when frame_id ==
  // 0)

  if (frame_id - 1 >= first_kf) {
    frames_to_try.insert(frame_id - 1);
  }

  if (frame_id - 2 >= first_kf) {
    frames_to_try.insert(frame_id - 2);
  }
  LOG(INFO) << "frames to try: " << dyno::container_to_string(frames_to_try);

  // Covisibility within the window: shared landmarks between each pair of
  // frames, built from the landmarks observed at the window frames only (cost
  // independent of the map size)
  dyno::utils::ChronoTimingStats covis_t("do_graph.opt.covis");
  const std::vector<dyno::FrameId> window_frames(frames_to_try.begin(),
                                                 frames_to_try.end());
  dyno::FastUnorderedMap<dyno::FrameId, dyno::TrackletIds> observed_by_frame;
  for (dyno::FrameId k0 : window_frames) {
    observed_by_frame[k0] = observedMapTracklets(k0, object_id_);
  }
  const Covisibilities covisibilities =
      computeWindowCovisibilities(window_frames, observed_by_frame);

  covis_t.stop();

  dyno::utils::ChronoTimingStats build_t("do_graph.opt.build");

  dyno::FastUnorderedMap<dyno::FrameId, std::vector<dyno::TrackletId>>
      selected_tracklets_by_frame;

  constexpr static size_t kMinSharedTracklets = 3;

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

  // after checking covibilities we select the frames to actually use in the
  // optimization this may slightly change the base (ie. configuration) frame we
  // use this is the case where not frames have covisability and while we dont
  // need all frames to see each other, there needs to be some overlap with the
  // first frame!
  std::vector<dyno::FrameId> frames_to_use;
  for (dyno::FrameId frame_id : frames_to_try) {
    auto selected_it = selected_tracklets_by_frame.find(frame_id);

    if (selected_it == selected_tracklets_by_frame.end() ||
        selected_it->second.empty()) {
      continue;
    }
    frames_to_use.push_back(frame_id);
  }

  const dyno::FrameId head = frame_id;
  LOG(INFO) << "head frame =" << head << " keyframes to use "
            << dyno::container_to_string(frames_to_use);
  // this handles the weirdly specific case that we only have 2 frames
  // with covisibilities (which either occurs right at the start or when we have
  // massive occlusion and we loose all tracks)
  // and since we only track by optical flow (no cross frame matching sadly)
  // we have very minimal constraints
  if (frames_to_use.size() < 3) {
    return;
  }
  // the first frame to use: we will estimate a motion from this frame (ie
  // H_W_base_k) this may get updated if we
  const dyno::FrameId base = *frames_to_use.begin();

  // frame_id is the head, therefore we need at least 2, but ideally 3 frames
  // between the head and the most recent keyframe
  if (head - base < 2) {
    return;
  }

  std::unordered_map<dyno::FrameId, gtsam::Pose3> initial_motions;
  std::unordered_map<dyno::FrameId, gtsam::Pose3> X_W_k_poses;
  // Anchor -> Base motion in W frame
  const dyno::Motion3ReferenceFrame H_W_A_B = states_.at(base).H_W_KF_k;
  CHECK_EQ(H_W_A_B.to(), base);
  // the anchor frame and base pose will not move during the optimisation
  const dyno::FrameId anchor_frame = H_W_A_B.from();
  // anchor pose
  const gtsam::Pose3 L_W_A = getPose(anchor_frame);
  const gtsam::Pose3 L_W_B = getPose(base);

  // 'inverse': Base -> Anchor motion in W frame, needed for computing Base ->
  // Motion in W
  // const gtsam::Pose3 H_W_B_A = L_W_B * ( L_W_A.inverse() * H_W_A_B.estimate()
  // *  L_W_A).inverse() * L_W_B.inverse(); Transform from the base-frame motion
  // representation back to the original anchor-frame motion representation.
  const gtsam::Pose3 H_W_B_A = L_W_A * L_W_B.inverse();
  // for each frame to try build an initial motion w.r.t base
  for (dyno::FrameId k0 : frames_to_use) {
    // the full motion from the anchor frame to k0
    const dyno::Motion3ReferenceFrame H_W_A_k = states_.at(k0).H_W_KF_k;
    // sanity check we all have the same anchor frame
    CHECK_EQ(anchor_frame, H_W_A_k.from());
    CHECK_EQ(k0, H_W_A_k.to());

    if (!isValidRotation(H_W_A_k)) {
      LOG(ERROR) << "Invalid H_W_A_k at frame " << k0;
    }

    /**
     * After lots of debugging it was found that there is some numerical
     * issues in doing a round trip reference frame transform (ie. transforming
     * into some local frame, doing a delta update in the local frame, and then
     * returning to the original frame) when the intermediate update is used
     * recursively to update the coordinate frame. The result is that we get
     * some blow up of orthogonality error in the rotation matrix of some
     * motion, which is then compounded when we initalise the new pose L <- H *
     * L. We did some Gtests with the help of Chat-GPT to show that when
     * maintaining two evolving poses, repeatedly computing their relative
     * transform, reconstructing an updated pose, and feeding the result back
     * into the next iteration somewhat reconstructs this error. Doing the
     * update in the lie-algebra helps prevent this numerical drift but in the
     * case of motions (where everthing is applied on the left) this appears to
     * help less? Instead we just ensure that our composed (transformed) motion
     * is also a valid SO(3). We apply the correction here becuase extensive
     * debugging showed that this is the first place we start seeing errors in
     * the orthogonality of the pose.
     */
    // TODO: could probably do a correct tangent update using the Adjoint
    const gtsam::Pose3 H_W_B_k =
        dyno::normalizeRotation(H_W_A_k.estimate() * H_W_B_A);
    if (!isValidRotation(H_W_B_k)) {
      LOG(ERROR) << "Invalid H_W_B_k at frame " << k0;
    }

    initial_motions[k0] = H_W_B_k;
    X_W_k_poses[k0] = vi_graph.getPose(k0);
  }

  gtsam::Values& values = this->getProblemValues();
  gtsam::NonlinearFactorGraph& graph = this->getProblemGraph();

  dyno::TrackletIds tracklets_with_update;

  std::stringstream ss;
  ss << "Do factor graph: ";

  size_t frames_used{0};
  for (dyno::FrameId frame_id : frames_to_use) {
    CHECK(stateExists(frame_id)) << frame_id;
    const gtsam::Symbol motion_sym = dyno::IdSymbol('H', frame_id);

    const gtsam::Pose3& X_W_k = X_W_k_poses.at(frame_id);
    // Each frame appears once in frames_to_try.
    values.insert(motion_sym, initial_motions[frame_id]);
    ++frames_used;

    const auto selected_it = selected_tracklets_by_frame.find(frame_id);
    const auto& selected_tracklets = selected_it->second;
    ss << "k= " << frame_id << " with n=" << selected_tracklets.size();

    for (dyno::TrackletId tracklet_id : selected_tracklets) {
      const auto lmk_node = observations_->getLandmark(tracklet_id);
      CHECK(lmk_node);

      const dyno::Landmark lmk_L = LandmarkMap::getLandmark(tracklet_id);

      auto [measurement, model] = lmk_node->getMeasurement(frame_id);
      model = dyno::factor_graph_tools::robustifyCauchy(cauchy_k_, model);

      // Insert each landmark variable only once.
      const gtsam::Symbol lmk_sym = dyno::IdSymbol('l', tracklet_id);
      if (!values.exists(lmk_sym)) {
        values.insert(lmk_sym, lmk_L);
        tracklets_with_update.push_back(tracklet_id);
      }

      // cache factors!
      graph.emplace_shared<dyno::StereoHybridMotionFactor2>(
          measurement, L_W_B, X_W_k, model, K_stereo_, motion_sym, lmk_sym,
          false);
    }
  }

  VLOG(5) << ss.str();

  LOG(INFO) << "Motions effected: " << dyno::container_to_string(frames_to_use);
  // add prior on base frame
  const gtsam::Symbol base_motion_sym = dyno::IdSymbol('H', base);
  graph.addPrior<gtsam::Pose3>(
      base_motion_sym, gtsam::Pose3::Identity(),
      gtsam::noiseModel::Isotropic::Sigma(6u, 0.00001));

  const gtsam::Symbol head_sym = dyno::IdSymbol('H', head);
  const gtsam::Symbol head_m1_sym = dyno::IdSymbol('H', head - 1);
  const gtsam::Symbol head_m2_sym = dyno::IdSymbol('H', head - 2);

  if (values.exists(head_sym) && values.exists(head_m1_sym) &&
      values.exists(head_m2_sym)) {
    LOG(INFO) << "Adding smoothing factor";
    gtsam::Vector6 sigmas;
    sigmas << 0.2, 0.2, 0.2, 0.1, 0.1, 0.1;
    // TODO: cache!
    gtsam::SharedNoiseModel model =
        gtsam::noiseModel::Isotropic::Sigmas(sigmas);
    graph.emplace_shared<dyno::HybridSmoothingFactor>(head_m2_sym, head_m1_sym,
                                                      head_sym, L_W_B, model);
  }
  build_t.stop();

  gtsam::Values optimised_values;
  dyno::utils::ChronoTimingStats solve_t("do_graph.opt.solve");
  dyno::NonlinearOptimizerSummary summary;
  try {
    summary = BaProblemInterface::optimize(optimised_values, 10);
  } catch (const gtsam::IndeterminantLinearSystemException& e) {
    // An under-constrained variable makes this object's window unsolvable.
    // Skip the refinement and keep the frontend estimates for this object
    // rather than aborting the whole pipeline.
    resetProblem();
    LOG(WARNING) << "Object BA j=" << objectId() << " at k=" << frame_id
                 << " skipped: indeterminant system near "
                 << gtsam::DefaultKeyFormatter(e.nearbyVariable());
    return;
  }
  solve_t.stop();

  resetProblem();

  VLOG(10) << "DO Initial error: " << summary.initial_error << " final error "
           << summary.final_error << " time[s] "
           << summary.cumulative_time_in_seconds
           << " #iterations= " << summary.numIterations();

  frames_affected = frames_to_use;
  for (dyno::FrameId k0 : frames_to_use) {
    // do not update anchor pose! Or i guess base frame?
    if (k0 == anchor_frame || k0 == base) {
      continue;
    }

    // the motion and velocity at k0 (and at the state after it) follow from
    // the refined poses (DoGraph::getMotion / getBodyVelocity)
    DOGraphState& state = states_.at(k0);
    const gtsam::Pose3 H_W_KF_k_old = state.H_W_KF_k;

    const gtsam::Pose3 H_W_B_k_refined =
        optimised_values.at<gtsam::Pose3>(dyno::IdSymbol('H', k0));
    const gtsam::Pose3 L_W_k_refined = H_W_B_k_refined * L_W_B;
    const gtsam::Pose3 H_W_A_k_refined = H_W_B_k_refined * H_W_A_B.estimate();

    // update state
    state.L_W_k = L_W_k_refined;
    state.H_W_KF_k.estimate_ = H_W_A_k_refined;

    CHECK_EQ(state.H_W_KF_k.from(), anchor_frame);
    CHECK_EQ(state.H_W_KF_k.to(), k0);
  }

  for (dyno::TrackletId id : tracklets_with_update) {
    gtsam::Point3 lmk =
        optimised_values.at<gtsam::Point3>(dyno::IdSymbol('l', id));
    setLandmark(id, lmk);
  }
}

}  // namespace dyno2
