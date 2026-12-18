#pragma once

#include "dynosam2/common/DynamicSlamInterface.hpp"
#include "dynosam2/common/Parameters.hpp"
#include "dynosam2/estimator/SlamBackend.hpp"
#include "dynosam2/frontend/Frontend.hpp"
#include "dynosam2/frontend/FrontendViz.hpp"
#include "dynosam_common/Trajectories.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_processing/ThreadSafeQueue.hpp"
#include "dynosam_sensors/ImuFrontend.hpp"
#include "dynosam_sensors/SensorRig.hpp"

namespace dyno2 {

// Eventually put the estimator here as well
class DynamicSlam : public DynamicSlamInterface {
 public:
  DYNO_POINTER_TYPEDEFS(DynamicSlam)

  DynamicSlam(const PipelineParameters& parameters,
              CanonicalSensorRig::Ptr sensor_rig);

  ~DynamicSlam();

  const SlamBackend& getEstimator() const { return estimator_; }

 protected:
  StateEstimate::Ptr spinOnce(dyno::VIFrontendInput::ConstPtr input) override;

 private:
  /// @brief Initialise pose from IMU measurements (assuming non-accelerating).
  /// @param imu_measurements
  /// @param T_WC
  /// @return
  bool initPoseImu(const dyno::ImuMeasurements& imu_measurements,
                   gtsam::Pose3& T_WC) const;

  /// @brief Check that the IMU gravity (n_gravity, expressed in W) agrees with
  /// the initial camera pose T_WC: the mean accelerometer direction, rotated
  /// into W, should oppose n_gravity. After initPoseImu (which aligns to the
  /// fixed W up axis) this checks n_gravity against the W definition; for
  /// datasets (W = first camera frame) it checks that the first frame is level.
  /// Warns if they disagree by more than a few degrees.
  void checkInitialGravity(const dyno::ImuMeasurements& imu_measurements,
                           const gtsam::Pose3& T_WC) const;

  /**
   * @brief Estimated object states for the object tracker of image k.
   *
   * For every object whose last state is at most --byte3d_max_prior_age frames
   * old and has a body velocity there (none at an anchor keyframe): its last
   * pose L_W, body twist, time, the camera pose of that frame and its current
   * map m_L. Empty unless --object_tracker=byte3d, so the default tracker pays
   * nothing.
   *
   * @param frame_id frame k
   * @param timestamp time of frame k
   * @param X_W_k predicted camera pose of frame k (motion prediction)
   * @return dyno::ObjectTrackingPrior
   */
  dyno::ObjectTrackingPrior makeObjectTrackingPrior(
      dyno::FrameId frame_id, dyno::Timestamp timestamp,
      const gtsam::Pose3& X_W_k) const;

  void shutdownThreads();

  /// @brief Performs FrontendViz processing in the background
  void visualisationLoop();

 private:
  PipelineParameters parameters_;
  CanonicalSensorRig::Ptr sensor_rig_;
  dyno::Camera::Ptr camera_;
  //! Set even when not in IMU mode
  dyno::CombinedPIMParamPtr imu_params_;

  Frontend frontend_;
  SlamBackend estimator_;

  bool first_frame_{true};

  /// @brief Viz responsible for matching/tracking drawing
  FrontendViz frontend_viz_;
  ThreadsafeQueue<FrontendViz::Data::Ptr> frontend_viz_data_queue_;
  /// @brief Thread running the frontend viz thread
  std::thread frontend_viz_thread_;

  std::atomic_bool is_shutdown_{false};
};

}  // namespace dyno2
