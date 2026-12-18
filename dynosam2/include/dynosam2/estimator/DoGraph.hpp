#pragma once

#include "dynosam2/estimator/BaGraph.hpp"
#include "dynosam2/estimator/VioGraph.hpp"
#include "dynosam2/frontend/Frame.hpp"
#include "dynosam_common/StructuredContainers.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_core/TrackingState.hpp"
#include "dynosam_sensors/Camera.hpp"
#include "dynosam_sensors/ImageContainer.hpp"
#include "dynosam_sensors/RGBDCamera.hpp"

namespace dyno2 {

// remember this is a motion from a frame to a frame
// TODO: hold factors so we dont need to rebuild them!?
struct DOGraphState {
  dyno::Timestamp timestamp{};
  //! Object pose
  gtsam::Pose3 L_W_k;
  // The frame-to-frame motion (H_W_km1_k) and the velocity are not stored:
  // DoGraph::getMotion / getBodyVelocity compute them from L_W_k of this and
  // the previous state, so they follow every update of the poses.
  // motion from anchor frame to current frame
  // this matches what is estimated by the full system
  dyno::Motion3ReferenceFrame H_W_KF_k;
  dyno::DoKeyframeType keyframe_status{dyno::DoKeyframeType::NonKeyFrame};

  /**
   * @brief  The current frame id, equivalent to the "to" frame of the contained
   * motion(s)
   *
   * @return dyno::FrameId
   */
  inline dyno::FrameId frameId() const {
    CHECK_EQ(H_W_KF_k.to(), H_W_KF_k.to());
    return H_W_KF_k.to();
  }

  inline dyno::FrameId anchorFrameId() const { return H_W_KF_k.from(); }
};

class DoGraph : public BaGraphStates<DOGraphState> {
 public:
  typedef BaGraphStates<DOGraphState> Base;
  typedef DOGraphState State;

  DYNO_POINTER_TYPEDEFS(DoGraph)
  DoGraph(dyno::Camera::Ptr camera, dyno::ObjectId object_id);
  virtual ~DoGraph() = default;

  inline dyno::ObjectId objectId() const noexcept { return object_id_; }

  // initalise of frame without state - this is the case as we need at least two
  // frames
  // before createing a state!
  FrameId initaliseFrame(DoFrame::Ptr frame);

  void initalizeNewAnchorState(DoFrame::Ptr do_frame, const gtsam::Pose3& L);

  // where j is current frame frame
  void initalizeStatesPropogate(DoFrame::Ptr do_frame_j,
                                const dyno::Motion3ReferenceFrame& G_i_ij,
                                const gtsam::Pose3 X_W_j,
                                const gtsam::Pose3 X_W_i);

  inline DoFrame::Ptr getFramePtr(dyno::FrameId frame_id) const {
    return this->getFrameAs<DoFrame>(
        dyno::TemporalObjectId{frame_id, object_id_});
  }

  void setRegularKeyframe(dyno::FrameId frame_id);

  bool getMapPoint(dyno::TrackletId id, dyno::FrameId frame_id,
                   MapPoint& map_point) const;
  size_t getMapPoints(dyno::FrameId frame_id, MapPointVector& map_points) const;

  const dyno::Motion3ReferenceFrame& keyframeMotion(
      dyno::FrameId frame_id) const;

  dyno::DoKeyframeType keyframeStatus(dyno::FrameId frame_id) const;

  const std::set<dyno::FrameId> activeKeyframes() const {
    return active_keyframes_;
  }

  const gtsam::Pose3& anchorPose(dyno::FrameId frame_id) const;
  const gtsam::Pose3& getPose(dyno::FrameId frame_id) const;

  /**
   * @brief Object motion in W from the previous state to frame_id, computed
   * from the current poses.
   *
   * H_W_km1_k = L_W_k * L_W_km1^-1, where km1 is the object's last state
   * before frame_id (usually k-1). Not stored, so it follows every refinement
   * of the poses.
   *
   * @param frame_id frame k of the state
   * @return dyno::Motion3ReferenceFrame H_W_km1_k from km1 to k; at an anchor
   * keyframe (the object frame L is redefined there) the identity from k to k
   */
  dyno::Motion3ReferenceFrame getMotion(dyno::FrameId frame_id) const;

  /**
   * @brief Body velocity of the object at frame_id, computed from its poses.
   *
   * The constant SE(3) twist that takes an earlier state's pose to this one:
   * L_W_k = L_W_prev * Exp(twist * (t_k - t_prev)) (computeBodyVelocity).
   * The earlier state is the object's span-th state before frame_id, or the
   * oldest one in the same anchor segment if there are fewer; frames where the
   * object was not estimated are skipped and the time between the two states
   * is used. A span > 1 averages out frame-to-frame pose noise. Not stored, so
   * it follows every refinement of the poses.
   *
   * TESTING ONLY (span > 1): a stand-in so the tracker can be tested with a
   * less noisy velocity. It is not the intended design: the estimates
   * themselves must hold smoothed velocities (velocity state /
   * constant-velocity model in the object BA). Today velocity is not a BA
   * variable, and the only smoothing (HybridSmoothingFactor, newest three
   * motions, loose sigmas) leaves the two-pose difference jittering by
   * several rad/s frame to frame. See docs/object_tracking_notes.md.
   *
   * @param frame_id frame k of the state
   * @param velocity_L [out] angular [rad/s] and linear [m/s] velocity, both in
   * the object frame L
   * @param span number of states back to difference over (>= 1)
   * @return false if frame_id has no state, or no previous state in the same
   * anchor segment: at an anchor keyframe the object frame L is redefined
   * (new centroid, identity rotation), so the poses either side of it are not
   * a motion of one frame
   */
  bool getBodyVelocity(dyno::FrameId frame_id, Velocity3& velocity_L,
                       size_t span = 1) const;

  /**
   * @brief The object's current map: its landmarks m_L in the object frame L.
   *
   * The landmarks held now (LandmarkMap), i.e. in the frame of the current
   * anchor segment. Static in L, but the map itself changes over time:
   * landmarks are added, refined by BA, removed as outliers, and cleared at an
   * anchor keyframe.
   *
   * @param m_L [out] landmarks in L (cleared first)
   */
  void getMap(gtsam::Point3Vector& m_L) const;

  Timestamp getTimestamp(dyno::FrameId frame_id) const;

  // TODo: and how to remove in the full graph as well?
  // Optionally returns the landmarks removed entirely and the individual
  // measurements removed (of landmarks that were kept)
  size_t removeOutliersByDetection(
      const VioGraph& vio_graph, dyno::TrackletIds* removed_landmarks = nullptr,
      std::vector<dyno::KeypointIdentifier>* removed_measurements = nullptr);

 protected:
  /** Adds a frame if it does not exist, otherwise checks that the incoming
   * frame is the same as the existing one.
   * Used in the initalizeNewAnchorState which often is called on the previous
   * frame id and therefore already has a DoFrame initalized!
   */
  FrameId maybeInitaliseFrame(DoFrame::Ptr frame);

  /**
   * @brief The object's previous state, if it is in the same object frame L
   * as frame_id (same anchor segment).
   *
   * @param frame_id frame k of the state (must exist)
   * @return const DOGraphState* the previous state; nullptr if frame_id is an
   * anchor keyframe or has no earlier state
   */
  const DOGraphState* previousStateInSegment(dyno::FrameId frame_id) const;

 protected:
  dyno::ObjectId object_id_;
  //! Keyframes since the last anchor keyframe
  std::set<dyno::FrameId> active_keyframes_;
  //! Buffer containing the last N active keyframes
  dyno::CircularBuffer<dyno::FrameId, 10> windowed_keyframes_;
};

class DoGraphEstimator : public DoGraph, public BaProblemInterface {
 public:
  DYNO_POINTER_TYPEDEFS(DoGraphEstimator)
  DoGraphEstimator(dyno::Camera::Ptr camera, dyno::ObjectId object_id)
      : DoGraph(camera, object_id) {}
  virtual ~DoGraphEstimator() = default;

  void optimize(dyno::FrameId frame_id, const VioGraph& vi_graph,
                std::vector<dyno::FrameId>& frames_affected,
                size_t keyframes_to_include = 1);

 private:
  //! Cauchy loss parameter for the object BA stereo motion factors, in units
  //! of the whitened error (i.e. multiples of the stereo measurement sigma).
  //! Residuals well below k are weighted ~quadratically; larger ones are
  //! down-weighted as 1 / (1 + (r/k)^2).
  double cauchy_k_{1.0};
};

}  // namespace dyno2
