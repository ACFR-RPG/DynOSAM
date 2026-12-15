
#pragma once

#include <gtsam/navigation/NavState.h>

#include "dynosam2/estimator/BaGraph.hpp"
#include "dynosam2/estimator/TrajectoryRecovery.hpp"
#include "dynosam2/frontend/Frame.hpp"
#include "dynosam_opt/NonlinearOptimizer.hpp"
#include "dynosam_sensors/Camera.hpp"
#include "dynosam_sensors/ImuFrontend.hpp"
#include "dynosam_sensors/RGBDCamera.hpp"

namespace dyno2 {

// TODO: hold factors so we dont need to rebuild them!?
struct VioGraphState {
  dyno::Timestamp timestamp{0.0};
  dyno::FrameId frame_id{0};
  // Viostate!
  gtsam::Pose3 pose_W;
  //! Velocity in world frame
  Velocity3 velocity_W;
  // IMU link
  bool is_keyframe{false};

  ImuError::Bias bias{};

  inline gtsam::NavState navState() const {
    return gtsam::NavState{pose_W, velocity_W.linear};
  }
};

class VioGraph : public BaGraphStates<VioGraphState> {
 public:
  typedef BaGraphStates<VioGraphState> Base;
  typedef VioGraphState State;

  DYNO_POINTER_TYPEDEFS(VioGraph)
  VioGraph(dyno::Camera::Ptr camera);
  virtual ~VioGraph() = default;

  // only set of IMU is to be used
  //! initial_bias is the bias of the first state; later states start from the
  //! previous state's bias
  void addImu(dyno::CombinedPIMParamPtr imu_config,
              const ImuError::Bias& initial_bias = {});
  dyno::CombinedPIMParamPtr getImuConfig() const { return imu_config_; }
  inline bool usingImu() const { return imu_config_ != nullptr; }

  // get landmark in estimated reference frame not map frame
  using LandmarkMap::getLandmark;

  void initaliseStates(ViFrame::Ptr frame, const gtsam::Pose3& pose);
  void initaliseStates(ViFrame::Ptr frame, const PoseVelocity3& state_W);
  void initaliseStates(ViFrame::Ptr frame, const gtsam::Pose3& pose,
                       const Velocity3& velocity_W);

  /// Frames first_frame..last_frame at their current poses (with relative
  /// poses and the frame before the range) as a trajectory recovery problem;
  /// the caller adds the corrections
  TrajectoryRecovery::Input trajectoryRecoveryInput(dyno::FrameId first_frame,
                                                    dyno::FrameId last_frame);

  inline ViFrame::Ptr getFramePtr(dyno::FrameId frame_id) const {
    return this->getFrameAs<ViFrame>(
        dyno::TemporalObjectId{frame_id, dyno::background_label});
  }

  /// @brief Sets the camera pose X_W at k. Is thread safe.
  /// @param frame_id
  /// @param pose
  void setPose(dyno::FrameId frame_id, const gtsam::Pose3& pose);
  void setVelocity(dyno::FrameId frame_id, const Velocity3& velocity_W);
  void setBias(dyno::FrameId frame_id, const ImuError::Bias& bias);

  /**
   * @brief The frames' IMU preintegrations merged over frame_a -> frame_b
   * (frames frame_a+1 .. frame_b each hold their own k-1 -> k interval), or
   * nullptr if any frame in between has none.
   */
  ImuError::Ptr mergedImuError(dyno::FrameId frame_a,
                               dyno::FrameId frame_b) const;

  void setVelocityFromPose(dyno::FrameId frame_id);

  const VioGraphState& getVioState(dyno::FrameId frame_id) const;

  /**
   * @brief Get the camera's pose X_W and velocity V_W at k. Thread safe.
   *
   * @param frame_id
   * @return PoseVelocity3
   */
  PoseVelocity3 getVioPoseVelocity(dyno::FrameId frame_id) const;

  /// @brief Get the camera pose X_W at k. Thread safe.
  /// @param frame_id
  /// @return
  const gtsam::Pose3& getPose(dyno::FrameId frame_id) const;

  /// @brief Get velocity in the world frame
  /// @param frame_id
  /// @return
  const Velocity3& getVelocity(dyno::FrameId frame_id) const;

  /// @brief Get velocity in the body frame of the camera
  /// @param frame_id
  /// @return
  // const Velocity3& getBodyVelocity(dyno::FrameId frame_id) const;

  Timestamp getTimestamp(dyno::FrameId frame_id) const;

  bool getMapPoint(dyno::TrackletId id, MapPoint& map_point) const;
  size_t getMapPoints(MapPointVector& map_points) const;
  size_t getMapPoints(MapPoints& map_points) const;

  bool poseExists(dyno::FrameId frame_id) const;
  // currently no removal of keyframe
  bool setKeyframe(dyno::FrameId id, bool is_keyframe);
  bool isKeyframe(dyno::FrameId id) const;

  /**
   * @brief Remove outliers in the current frame if measurements exceed a
   * minimum reprojection error with the map or are projected ont an object in
   * the current frame
   *
   * @param frame
   * @param tids_removed
   * @return size_t
   */
  [[maybe_unused]] size_t removeOutliers(
      ViFrame::Ptr frame, std::vector<dyno::TrackletId>& tids_removed);

  // active keyframes
  const std::set<dyno::FrameId>& keyFrames() const;

  /**
   * @brief Update the keyframe sets after the BA of the current frame k.
   *
   * Local keyframes (keyframes_: BA window, triangulation, keyframe
   * decision): the num_keyframes most recent keyframes.
   *
   * Matching keyframes (matching_keyframes_: the reference keyframes of the
   * map matching at the next keyframe): the local keyframes plus those of the
   * num_candidates most recent keyframes that are not local but of whose
   * landmarks at least kMinVisibleLandmarks project into frame k (pose after
   * the BA). Older keyframes only contribute their landmarks (merged by id);
   * their poses do not come back into the BA window.
   */
  bool pruneKeyframes(size_t num_keyframes, size_t num_candidates);

  //! Reference keyframes for the map matching (see pruneKeyframes)
  const std::set<dyno::FrameId>& matchingKeyframes() const {
    return matching_keyframes_;
  }

  /// Number of the keyframe's landmarks that project into the camera with
  /// pose X_C_W (in front of it, inside the image)
  size_t keyframeVisibility(dyno::FrameId keyframe_id,
                            const gtsam::Pose3& X_C_W) const;

 private:
  VioGraphState& initaliseStatesWithPose(ViFrame::Ptr frame,
                                         const gtsam::Pose3& pose);

  void setStateVelocityFromPose(VioGraphState& current_state);

 protected:
  CombinedPIMParamPtr imu_config_{nullptr};
  ImuError::Bias initial_bias_{};

  //! IMU bias reference for the window's bias prior: the bias estimate of the
  //! newest keyframe that left the window, and its time (the initial bias at
  //! the first state until the first keyframe is pruned)
  struct BiasReference {
    ImuError::Bias bias{};
    dyno::Timestamp timestamp{0};
  };
  BiasReference bias_reference_;
  //! Active keyframes used for selection and bundle adjustmement!
  std::set<dyno::FrameId> keyframes_;
  //! Every keyframe ever made, newest last (candidates for keyframes_)
  std::vector<dyno::FrameId> keyframe_history_;
  //! Local keyframes plus visible recent ones (map matching references)
  std::set<dyno::FrameId> matching_keyframes_;
  //! Mutex lock for the few functions that we expect to be accessed by thread
  //! This is mostly the get/set camera pose function which is needed by the
  //! DoGraph Otherwise we try and keep multi-thread access to a minimum for
  //! safety and speed
  mutable std::mutex mutex_;
};

class VioGraphEstimator : public VioGraph, public BaProblemInterface {
 public:
  DYNO_POINTER_TYPEDEFS(VioGraphEstimator)
  VioGraphEstimator(dyno::Camera::Ptr camera)
      : VioGraph(camera),
        // interpolation: as accurate as the original PGO (3 iterations) on
        // KITTI 0004, parking_lot and OMD-150, 10-20x cheaper. For PGO use
        // std::make_shared<PgoTrajectoryRecovery>()
        trajectory_recovery_(
            std::make_shared<InterpolationTrajectoryRecovery>()) {}

  void optimize(dyno::FrameId frame_id,
                std::vector<dyno::FrameId>& frames_affected,
                bool only_states = false);

 private:
  /**
   * @brief IMU path of the BA: velocity (v) and bias (b) variables at every
   * window frame, a CombinedImuFactor between each pair of consecutive window
   * frames, a weak velocity prior on the oldest frame and a bias prior centred
   * on the bias reference.
   */
  void addImuFactors(const std::vector<dyno::FrameId>& frames,
                     gtsam::Values& values,
                     gtsam::NonlinearFactorGraph& graph) const;

  /**
   * @brief Noise of the prior that holds the oldest window frame's pose fixed.
   * Without an IMU it fixes all 6 DoF; with an IMU only yaw and position (the
   * gauge), while roll and pitch (observable from gravity) get the weak
   * prior_tilt_sigma_.
   */
  gtsam::SharedNoiseModel fixedPoseNoise(const gtsam::Pose3& X_W) const;

  /**
   * @brief Add stereo observations of the given (free) landmarks from up to
   * max_observers keyframes older than anchor_frame. Those keyframe poses are
   * added as variables held at their current estimate by a tight prior.
   */
  void addOutsideObservations(dyno::FrameId anchor_frame,
                              const dyno::TrackletIds& tracklets,
                              size_t max_observers, gtsam::Values& values,
                              gtsam::NonlinearFactorGraph& graph) const;

  /// The window frames from the BA plus every frame between them, as a
  /// trajectory recovery problem (frames anchor..head, current poses)
  TrajectoryRecovery::Input makeTrajectoryRecoveryInput(
      dyno::FrameId anchor_frame, dyno::FrameId head_frame,
      const std::vector<dyno::FrameId>& window_frames,
      const gtsam::Values& optimised_values, bool use_imu_factors);

  //! Recovers the regular frames between the window frames after each BA
  TrajectoryRecovery::Ptr trajectory_recovery_;

  //! Cauchy loss parameter for the VIO BA stereo reprojection factors, in units
  //! of the whitened error (i.e. multiples of the stereo measurement sigma).
  //! Residuals well below k are weighted ~quadratically; larger ones are
  //! down-weighted as 1 / (1 + (r/k)^2).
  double cauchy_k_{1.0};

  //! Number of keyframes older than the BA window (most recent first) whose
  //! observations of each refined landmark are added to the structure BA, with
  //! their poses held fixed. They pin the landmarks so the window cannot slide
  //! with them. Hardcoded for now (2 tested on KITTI/VIODE; 1 and 4 not).
  size_t max_outside_observers_{2};

  //! Weak prior on the oldest window frame's velocity [m/s] (IMU path),
  //! re-centred on its estimate every solve. Hand-set (no marginalisation in
  //! the window; the full smoother keeps the long-term estimate).
  double prior_velocity_sigma_{0.3};
  //! Weak prior on the oldest window frame's roll and pitch [rad] (IMU path):
  //! gravity corrects tilt; yaw and position stay fixed (the gauge)
  double prior_tilt_sigma_{0.05};
};

}  // namespace dyno2
