#pragma once

#include <glog/logging.h>

#include "dynosam2/common/DynamicSlamInterface.hpp"
#include "dynosam2/estimator/SlamBackend.hpp"
#include "dynosam_common/Trajectories.hpp"
#include "dynosam_common/Transforms.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_core/GroundTruthPacket.hpp"
#include "dynosam_processing/ImageViewer.hpp"
#include "dynosam_sensors/SensorRig.hpp"

namespace dyno2 {

typedef dyno::Trajectory<PoseVelocity3> VIOTrajectory;

class DynamicSlamVisualizer {
 public:
  DynamicSlamVisualizer(dyno::CanonicalSensorRig::Ptr sensor_rig,
                        const SlamBackend* estimator);
  virtual ~DynamicSlamVisualizer() {}

  // viz data AND estimator update!
  // this function is called asynchronously!
  virtual void publishEstimatorUpdate(
      const PublicationData& publication_data) = 0;

  /// @brief Set external image display queue
  /// @param display_queue
  void setDisplayQueue(dyno::ImageDisplayQueue* display_queue);

  /// @brief Adds an image display to the ImageQueueDisplayer. Must be called
  /// after setDisplayQueue.
  /// @param display
  void addImageDisplay(dyno::ImageDisplay::Ptr display);

  /// @brief Draw images from the image displayer (if set).
  void displayImages();

  void setGroundTruth(const dyno::SharedGroundTruth& ground_truth);

 protected:
  inline gtsam::Pose3 cameraToRobotFrame(const gtsam::Pose3& X_W_C) {
    return dyno::changeBasis(T_RC_, X_W_C);
  }

  inline dyno::PoseWithMotion cameraToRobotFrame(
      const dyno::PoseWithMotion& entry_W_C) {
    dyno::PoseWithMotion entry_W_R = entry_W_C;
    entry_W_R.pose = dyno::changeBasis(T_RC_, entry_W_C.pose);

    // explicit conversion to pose3
    const gtsam::Pose3& H_WC = entry_W_C.motion;
    entry_W_R.motion.estimate() = dyno::changeBasis(T_RC_, H_WC);
    return entry_W_R;
  }

  inline PoseVelocity3 cameraToRobotFrame(const PoseVelocity3& entry_W_C) {
    PoseVelocity3 entry_W_R = entry_W_C;
    entry_W_R.pose = dyno::changeBasis(T_RC_, entry_W_C.pose);

    const gtsam::Rot3& R_RC = T_RC_.rotation();
    entry_W_R.velocity.linear = R_RC * entry_W_C.velocity.linear;
    entry_W_R.velocity.angular = R_RC * entry_W_C.velocity.angular;
    return entry_W_R;
  }

  /**
   * @brief Converts an object's body velocity into the robot convention.
   *
   * Object poses are converted with changeBasis, L_R = T_RC * L * T_RC^-1,
   * which changes the body frame as well as the world frame, so the body twist
   * transforms with the adjoint: twist_R = Ad(T_RC) * twist (exact even when
   * T_RC has a translation).
   *
   * @param velocity_L body velocity (DoGraph::getBodyVelocity) in the
   * estimator's object frame L (camera convention)
   * @return Velocity3 body velocity in the object frame in the robot
   * convention
   */
  inline Velocity3 cameraToRobotFrame(const Velocity3& velocity_L) {
    const gtsam::Vector6 twist_R = T_RC_.AdjointMap() * velocity_L.twist();
    return Velocity3{twist_R.tail<3>(), twist_R.head<3>()};
  }

  /**
   * @brief Converts an object's odometry into the robot convention.
   *
   * The pose and the motion change basis (changeBasis), the body velocity as
   * in cameraToRobotFrame(const Velocity3&); the object id and timestamp are
   * unchanged.
   *
   * @param odometry_C object odometry in the estimator's (camera) convention
   * @return ObjectOdometry the same odometry in the robot convention
   */
  inline ObjectOdometry cameraToRobotFrame(const ObjectOdometry& odometry_C) {
    ObjectOdometry odometry_R = odometry_C;
    odometry_R.L_W_k = dyno::changeBasis(T_RC_, odometry_C.L_W_k);
    const gtsam::Pose3& H_W_km1_k_C = odometry_C.H_W_km1_k;
    odometry_R.H_W_km1_k.estimate() = dyno::changeBasis(T_RC_, H_W_km1_k_C);
    odometry_R.velocity_L = cameraToRobotFrame(odometry_C.velocity_L);
    return odometry_R;
  }

  bool getGroundtruthPacket(
      FrameId fid, dyno::GroundTruthInputPacket& ground_truth_packet) const;
  bool updateGroundtruthTrajectories(dyno::FrameId fid);

  inline bool hasGroundtruth() const { return shared_ground_truth_.valid(); }

 protected:
  dyno::CanonicalSensorRig::Ptr sensor_rig_{nullptr};
  const SlamBackend* estimator_{nullptr};
  //! Cached extrinsics transform (camera -> robot frame)
  gtsam::Pose3 T_RC_;
  //! ROS style frame ids for output frames
  dyno::ReferenceFrames reference_frames_;

  dyno::ImageQueueDisplayer::UniquePtr image_displayer_{nullptr};
  dyno::SharedGroundTruth shared_ground_truth_;

  // keep the camera in robot coordinate frame, not estimated (camera) frame
  VIOTrajectory camera_trajectory_;
  //! estimated object odometry, in the robot convention
  ObjectOdometryTrajectories object_trajectories_;

  dyno::PoseTrajectory camera_trajectory_gt_;
  dyno::MultiObjectTrajectories object_trajectories_gt_;
};

}  // namespace dyno2
