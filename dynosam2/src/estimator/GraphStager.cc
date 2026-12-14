#include "dynosam2/estimator/GraphStager.hpp"

namespace dyno2 {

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
  // the full graph only holds keyframes (it also filters the measurements of
  // this frame's triangulation at older frames by keyframe)
  if (graph_.isKeyframe(frame_id_)) {
    full_graph.addStaticMeasurements(graph_, measurements_);
  }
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
