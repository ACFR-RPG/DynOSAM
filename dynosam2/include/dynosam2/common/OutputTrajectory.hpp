#pragma once

#include "dynosam2/common/DynamicSlamInterface.hpp"
#include "dynosam2/common/Types.hpp"
#include "dynosam2/estimator/SlamBackend.hpp"
#include "dynosam_common/logger/Logger.hpp"
#include "dynosam_core/EstimationLogger.hpp"
#include "dynosam_core/GroundTruthPacket.hpp"

namespace dyno2 {

/// @brief The estimation logger with dynosam2's own types (the base,
/// dynosam_core's EstimationModuleLogger, does not know them)
class EstimationLogger : public EstimationModuleLogger {
 public:
  using EstimationModuleLogger::EstimationModuleLogger;
  using EstimationModuleLogger::logMapPoints;

  /// Map points (world frame) into <module>_map_points_log.csv, each with the
  /// frame it is logged at
  void logMapPoints(dyno::FrameId frame_id, const MapPointVector& map_points);
};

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
  EstimationLogger odometry_logger_;
  //! dynosam2_map_matching_log.csv: one row per landmark re-found by VIO map
  //! matching (frame_id, tracklet_id, linked_keyframe, outside_window); a
  //! keyframe where matching ran and found nothing has one row with
  //! tracklet_id = linked_keyframe = -1
  dyno::CsvWriterToFile map_matching_csv_;

  void logMapMatching(dyno::FrameId frame_id,
                      const VioMapMatchingResult& map_matching);
};

}  // namespace dyno2
