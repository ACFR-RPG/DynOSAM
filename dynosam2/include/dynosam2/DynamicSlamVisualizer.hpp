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
  dyno::MultiObjectTrajectories object_trajectories_;

  dyno::PoseTrajectory camera_trajectory_gt_;
  dyno::MultiObjectTrajectories object_trajectories_gt_;
};

}  // namespace dyno2
