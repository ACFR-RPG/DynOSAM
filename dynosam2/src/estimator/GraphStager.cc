#include "dynosam2/estimator/GraphStager.hpp"

#include <glog/logging.h>

#include <algorithm>

namespace dyno2 {

// --- PendingMeasurements -----------------------------------------------------

bool PendingMeasurements::add(const dyno::KeypointIdentifier& kpi) {
  // all measurements of one graph share its object id
  if (!object_id_) {
    object_id_ = kpi.objectId();
  }
  CHECK_EQ(kpi.objectId(), *object_id_)
      << "Pending measurements of one graph must share one object id";

  // the set first: a duplicate changes nothing
  if (!measurements_.insert(kpi).second) {
    return false;
  }
  by_landmark_[kpi.trackletId()].push_back(kpi.frameId());
  return true;
}

bool PendingMeasurements::remove(const dyno::KeypointIdentifier& kpi) {
  if (measurements_.erase(kpi) == 0) {
    return false;
  }

  // keep the landmark index in step; drop the landmark once it has none left
  auto it = by_landmark_.find(kpi.trackletId());
  CHECK(it != by_landmark_.end());
  std::vector<dyno::FrameId>& frames = it->second;
  frames.erase(std::remove(frames.begin(), frames.end(), kpi.frameId()),
               frames.end());
  if (frames.empty()) {
    by_landmark_.erase(it);
  }
  return true;
}

size_t PendingMeasurements::removeLandmark(dyno::TrackletId tid) {
  auto it = by_landmark_.find(tid);
  if (it == by_landmark_.end()) {
    return 0;
  }

  // the landmark's measurements leave the set, then the landmark the index
  const size_t num_removed = it->second.size();
  for (const dyno::FrameId fid : it->second) {
    measurements_.erase(dyno::KeypointIdentifier(fid, tid, *object_id_));
  }
  by_landmark_.erase(it);
  return num_removed;
}

bool PendingMeasurements::renameLandmark(dyno::TrackletId from_id,
                                         dyno::TrackletId to_id) {
  if (from_id == to_id) {
    return false;
  }
  auto from_it = by_landmark_.find(from_id);
  if (from_it == by_landmark_.end()) {
    return true;
  }

  // check everything before changing anything: no frame may measure both
  auto to_it = by_landmark_.find(to_id);
  if (to_it != by_landmark_.end()) {
    for (const dyno::FrameId fid : from_it->second) {
      if (std::find(to_it->second.begin(), to_it->second.end(), fid) !=
          to_it->second.end()) {
        return false;
      }
    }
  }

  // take from_id's frames out of the index first: inserting into a flat map
  // can rehash and invalidate iterators into it
  const std::vector<dyno::FrameId> frames = std::move(from_it->second);
  by_landmark_.erase(from_it);

  // the same frames, now measuring to_id
  std::vector<dyno::FrameId>& to_frames = by_landmark_[to_id];
  for (const dyno::FrameId fid : frames) {
    measurements_.erase(dyno::KeypointIdentifier(fid, from_id, *object_id_));
    measurements_.insert(dyno::KeypointIdentifier(fid, to_id, *object_id_));
    to_frames.push_back(fid);
  }
  return true;
}

bool PendingMeasurements::contains(const dyno::KeypointIdentifier& kpi) const {
  return measurements_.find(kpi) != measurements_.end();
}

size_t PendingMeasurements::count(dyno::TrackletId tid) const {
  auto it = by_landmark_.find(tid);
  return it == by_landmark_.end() ? 0u : it->second.size();
}

std::vector<dyno::KeypointIdentifier> PendingMeasurements::toVector() const {
  return std::vector<dyno::KeypointIdentifier>(measurements_.begin(),
                                               measurements_.end());
}

// --- VioStager ---------------------------------------------------------------

void VioStager::initaliseState(ViFrame::Ptr frame, const gtsam::Pose3& X_W) {
  CHECK_EQ(frame->getFrameId(), frame_id_);
  graph_.initaliseStates(frame, X_W);
}

void VioStager::initaliseState(ViFrame::Ptr frame, const gtsam::Pose3& X_W,
                               const Velocity3& v_W) {
  CHECK_EQ(frame->getFrameId(), frame_id_);
  graph_.initaliseStates(frame, X_W, v_W);
}

void VioStager::initaliseState(ViFrame::Ptr frame,
                               const PoseVelocity3& state_W) {
  CHECK_EQ(frame->getFrameId(), frame_id_);
  graph_.initaliseStates(frame, state_W);
}

void VioStager::setKeyframe() { graph_.setKeyframe(frame_id_, true); }

size_t VioStager::removeOutliers(ViFrame::Ptr frame,
                                 std::vector<dyno::TrackletId>& tids_removed) {
  const size_t num_inliers = graph_.removeOutliers(frame, tids_removed);
  for (const dyno::TrackletId tid : tids_removed) {
    dropPending(dyno::KeypointIdentifier(frame->getFrameId(), tid,
                                         dyno::background_label));
  }
  return num_inliers;
}

void VioStager::commit(FullGraph& full_graph) const {
  // only keyframes go to the full graph: this frame's content if it is one,
  // and of that only the observations at keyframes (triangulation also adds
  // observations at older keyframes)
  if (!graph_.isKeyframe(frame_id_)) {
    return;
  }
  // values read now: after the BA, with no solve running
  VioFullGraphUpdate update;
  for (const dyno::KeypointIdentifier& kpi : measurements()) {
    const dyno::FrameId fid = kpi.frameId();
    if (!graph_.isKeyframe(fid)) {
      continue;
    }
    // the measurement
    VioFullGraphUpdate::Observation observation;
    observation.kpi = kpi;
    CHECK(graph_.getMeasurement(kpi, observation.measurement));
    update.observations.push_back(observation);

    // initial values, once per keyframe and per landmark
    if (update.keyframe_states.count(fid) == 0) {
      update.keyframe_states.emplace(fid, graph_.getVioState(fid));
    }
    const dyno::TrackletId tid = kpi.trackletId();
    if (update.landmarks.count(tid) == 0) {
      CHECK(graph_.landmarkExists(tid));
      update.landmarks.emplace(tid, graph_.getLandmark(tid));
    }
  }
  // the keyframe itself, observed or not (on the IMU path it always enters
  // the full graph, linked to the previous full-graph keyframe)
  update.keyframe = frame_id_;
  update.keyframe_states.emplace(frame_id_, graph_.getVioState(frame_id_));
  if (graph_.usingImu()) {
    update.with_imu = true;
    const std::optional<dyno::FrameId> previous = full_graph.lastKeyframe();
    if (previous && *previous < frame_id_) {
      update.imu_from = *previous;
      update.imu = graph_.mergedImuError(*previous, frame_id_);
    }
  }
  full_graph.addVioUpdate(update);
}

// --- DoStager ----------------------------------------------------------------

dyno::FrameId DoStager::initaliseFrame(DoFrame::Ptr frame) {
  return graph_.initaliseFrame(frame);
}

void DoStager::initaliseAnchorState(DoFrame::Ptr frame,
                                    const gtsam::Pose3& L_W) {
  graph_.initalizeNewAnchorState(frame, L_W);
}

void DoStager::initaliseStatePropagate(
    DoFrame::Ptr frame_j, const dyno::Motion3ReferenceFrame& G_i_ij,
    const gtsam::Pose3& X_W_j, const gtsam::Pose3& X_W_i) {
  CHECK_EQ(frame_j->getFrameId(), frame_id_);
  graph_.initalizeStatesPropogate(frame_j, G_i_ij, X_W_j, X_W_i);
}

void DoStager::setKeyframe() { graph_.setRegularKeyframe(frame_id_); }

size_t DoStager::removeOutliersByDetection(const VioGraph& vio_graph) {
  dyno::TrackletIds removed_landmarks;
  std::vector<dyno::KeypointIdentifier> removed_measurements;
  const size_t num_removed = graph_.removeOutliersByDetection(
      vio_graph, &removed_landmarks, &removed_measurements);
  for (const dyno::TrackletId tid : removed_landmarks) {
    dropPendingLandmark(tid);
  }
  for (const dyno::KeypointIdentifier& kpi : removed_measurements) {
    dropPending(kpi);
  }
  return num_removed;
}

void DoStager::commit(FullGraph&) const {}

}  // namespace dyno2
