
#pragma once

#include <gtsam/navigation/NavState.h>

#include "dynosam2/estimator/BaGraph.hpp"
#include "dynosam2/estimator/KeyframeSpatialIndex.hpp"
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

  /// Frames first_frame..last_frame as a trajectory to recover: their
  /// current pose, velocity and timestamp, and their frontend relative pose
  TrajectoryRecovery::AbsRelPoseTrajectory trajectory(dyno::FrameId first_frame,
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

  //! The local keyframes: the BA window's keyframes (at most
  //! num_static_keyframes after pruneKeyframes), also used for the keyframe
  //! decision and triangulation
  const std::set<dyno::FrameId>& localKeyframes() const;

  /**
   * @brief Prune the local keyframes after the BA of the current frame k.
   *
   * Local keyframes (local_keyframes_, localKeyframes(): BA window,
   * triangulation, keyframe decision): the num_local_keyframes most recent
   * keyframes. Pruned keyframes release their images.
   */
  bool pruneKeyframes(size_t num_local_keyframes);

  /**
   * @brief Select the support views after pruneKeyframes (only needed with
   * map matching).
   *
   * Support views (support_views_, supportViews(): the reference keyframes of
   * the map matching at the next keyframe), chosen by historical support view
   * selection; each support view other than the local keyframes needs at
   * least kMinVisibleLandmarks of its landmarks to project into frame k (pose
   * after the BA):
   *  - the local keyframes;
   *  - recent support views: of the num_recent_keyframes most recent
   *    keyframes, those in view. These most recent keyframes include the
   *    local keyframes (the newest num_local_keyframes of them), so only the
   *    num_recent_keyframes - num_local_keyframes older ones can be added:
   *    none when num_recent_keyframes <= num_local_keyframes (warned every
   *    1000 frames);
   *  - spatial support views (if use_spatial_support_views): up to
   *    kSpatialMaxViews keyframes older than the recent ones and near frame
   *    k in the keyframe spatial index (position and viewing direction), the
   *    nearest kSpatialNumTested tested for visibility and the most visible
   *    kept.
   * Older keyframes only contribute their landmarks (merged by id); their
   * poses do not come back into the BA window.
   */
  void selectSupportViews(size_t num_recent_keyframes,
                          bool use_spatial_support_views);

  //! The support views: the map matching's reference keyframes (the local
  //! keyframes plus the recent and spatial support views, see
  //! selectSupportViews; empty if it is never called)
  const std::set<dyno::FrameId>& supportViews() const { return support_views_; }

  /// Number of the keyframe's landmarks that project into the camera with
  /// pose X_C_W (in front of it, inside the image)
  size_t keyframeVisibility(dyno::FrameId keyframe_id,
                            const gtsam::Pose3& X_C_W) const;

  //! a recent or spatial support view needs at least this many landmarks in
  //! view of frame k
  static constexpr size_t kMinVisibleLandmarks = 10;
  //! Spatial support views (selectSupportViews), fixed from the VIODE and
  //! KITTI tests (Dec 2026): largest distance (m) between the camera centres
  //! of frame k and a keyframe, also the spatial index's voxel size
  static constexpr double kSpatialRadius = 5.0;
  //! largest angle (deg) between the optical axes of frame k and a keyframe
  static constexpr double kSpatialMaxAngleDeg = 45.0;
  //! the nearest keyframes tested for visibility (the expensive test)
  static constexpr size_t kSpatialNumTested = 20;
  //! most spatial support views added (M: the most visible of those tested)
  static constexpr size_t kSpatialMaxViews = 5;

 private:
  VioGraphState& initaliseStatesWithPose(ViFrame::Ptr frame,
                                         const gtsam::Pose3& pose);

  void setStateVelocityFromPose(VioGraphState& current_state);

  //! the num_keyframes most recent keyframes, oldest first
  std::vector<dyno::FrameId> mostRecentKeyframes(size_t num_keyframes) const;
  //! recent_keyframes that are not local and in view of frame k
  std::set<dyno::FrameId> selectRecentSupportViews(
      const std::vector<dyno::FrameId>& recent_keyframes,
      const std::set<dyno::FrameId>& local_keyframes,
      const gtsam::Pose3& X_W_k) const;
  //! keyframes older than older_than, near frame k and in view of it (see
  //! selectSupportViews)
  std::set<dyno::FrameId> selectSpatialSupportViews(
      const gtsam::Pose3& X_W_k, dyno::FrameId older_than) const;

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
  //! Local keyframes: the BA window's keyframes, also used for the keyframe
  //! decision and triangulation (see pruneKeyframes)
  std::set<dyno::FrameId> local_keyframes_;
  //! Every keyframe ever made, newest last (candidates for local_keyframes_)
  std::vector<dyno::FrameId> keyframe_history_;
  //! Support views: the map matching's reference keyframes (see
  //! selectSupportViews)
  std::set<dyno::FrameId> support_views_;
  //! Every keyframe by camera position, kept in step with the keyframe poses
  //! by setPose (BA write-back and full-graph sync)
  KeyframeSpatialIndex keyframe_index_;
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

  /// The window frames' BA poses (and, on the IMU path, BA linear
  /// velocities) as corrections for the trajectory recovery
  TrajectoryRecovery::Corrections windowCorrections(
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
