#pragma once

#include "dynosam2/common/DynamicSlamInterface.hpp"
#include "dynosam2/common/Types.hpp"
#include "dynosam2/estimator/SlamBackend.hpp"
#include "dynosam_core/EstimationLogger.hpp"
#include "dynosam_core/GroundTruthPacket.hpp"

namespace dyno2 {

/**
 * @brief Mantains ground truth (if available) and current estimated
 * trajectories (in estimation frame) ready to be logged to file as necessary.
 *
 * This is mantained separate to the trajectories in the Visualiser becuase they
 * are stored in robotic convention while we log in the estimation frame. In
 * addition we log to file in a separate module so we can 1. do it
 * asynchronously and 2. perform other logging tasks as necessary.
 *
 */
class OutputTrajectory {
 public:
  DYNO_POINTER_TYPEDEFS(OutputTrajectory)

  OutputTrajectory(const SlamBackend* estimator);

  void setGroundTruth(const dyno::SharedGroundTruth& ground_truth);
  bool logOdometries(const PublicationData::ConstPtr& input);
  bool logFullTrajectory();

 private:
  // bool updateTrajectories(const PublicationData::ConstPtr& input,
  // dyno::ObjectIds& involved_objects); bool logOdometries(dyno::FrameId
  // frame_id, dyno::Timestamp timestamp,
  //                  dyno::ObjectIds involved_objects);

 private:
  const SlamBackend* estimator_{nullptr};
  dyno::SharedGroundTruth ground_truth_;
  EstimationModuleLogger odometry_logger_;
};

}  // namespace dyno2
