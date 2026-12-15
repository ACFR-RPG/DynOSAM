#include "dynosam2/common/OutputTrajectory.hpp"

#include <glog/logging.h>

namespace dyno2 {

namespace {

/**
 * @brief Log every entry of every object trajectory separately, so an
 * exception from one entry (e.g. a malformed motion) only drops that entry
 * instead of the remaining objects/frames.
 *
 * @return size_t number of entries that failed to log.
 */
size_t logObjectEntriesSafely(
    EstimationModuleLogger& logger,
    const dyno::MultiObjectTrajectories& object_trajectories,
    const std::optional<dyno::GroundTruthPacketMap>& gt_packets) {
  size_t num_failed = 0;
  for (const auto& [object_id, trajectory] : object_trajectories) {
    // single-object container so each call logs exactly one entry
    dyno::MultiObjectTrajectories single_object;
    single_object[object_id] = trajectory;

    size_t num_failed_object = 0;
    std::string first_error;
    for (const auto& entry : trajectory) {
      try {
        logger.logObjectTrajectory(entry.frame_id, single_object, gt_packets);
      } catch (const std::exception& e) {
        if (num_failed_object++ == 0) first_error = e.what();
      }
    }

    // one warning per object rather than per entry
    if (num_failed_object > 0) {
      LOG(WARNING) << "Failed to log " << num_failed_object << "/"
                   << trajectory.size() << " entries for object j=" << object_id
                   << ". First error: " << first_error;
    }
    num_failed += num_failed_object;
  }
  return num_failed;
}

}  // namespace

void EstimationLogger::logMapPoints(dyno::FrameId frame_id,
                                    const MapPointVector& map_points) {
  for (const MapPoint& map_point : map_points) {
    map_points_csv_ << frame_id << map_point.object_id << map_point.id
                    << map_point.p_W(0) << map_point.p_W(1) << map_point.p_W(2);
  }
}

OutputTrajectory::OutputTrajectory(const SlamBackend* estimator)
    : estimator_(CHECK_NOTNULL(estimator)),
      odometry_logger_("dynosam2_tracking"),
      map_matching_csv_("dynosam2_map_matching_log.csv",
                        dyno::CsvHeader(std::vector<std::string>{
                            "frame_id", "tracklet_id", "linked_keyframe",
                            "outside_window"})) {}

void OutputTrajectory::logMapMatching(
    dyno::FrameId frame_id, const VioMapMatchingResult& map_matching) {
  if (map_matching.merged.empty()) {
    map_matching_csv_ << frame_id << -1 << -1 << 0;
    return;
  }
  for (const auto& [tracklet_id, keyframe_id] : map_matching.merged) {
    const bool outside_window =
        map_matching.keyframe_links.at(keyframe_id).outside_window;
    map_matching_csv_ << frame_id << tracklet_id << keyframe_id
                      << (outside_window ? 1 : 0);
  }
}

void OutputTrajectory::setGroundTruth(
    const dyno::SharedGroundTruth& ground_truth) {
  ground_truth_ = ground_truth;
}
bool OutputTrajectory::logOdometries(const PublicationData::ConstPtr& input) {
  const dyno::FrameId frame_id = input->frame_id;
  const dyno::Timestamp timestamp = input->timestamp;
  VLOG(20) << "In OutputTrajectory::logOdometries k=" << frame_id;

  // (needs no ground truth)
  if (input->map_matching) {
    logMapMatching(frame_id, *input->map_matching);
  }

  if (!ground_truth_.valid()) {
    return false;
  }
  // one snapshot of the ground truth for this frame's logging
  const std::optional<dyno::GroundTruthPacketMap> gt_packets =
      ground_truth_.access();

  // Camera and objects are logged independently: a failure in one must not
  // lose the other (logging must never take down the pipeline)
  try {
    dyno::PoseTrajectory camera_trajectory;
    camera_trajectory.insert(frame_id, timestamp,
                             estimator_->getVioPose(frame_id));
    odometry_logger_.logCameraPose(frame_id, camera_trajectory, gt_packets);
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to log camera pose k=" << frame_id << ": "
                 << e.what();
  }

  try {
    dyno::MultiObjectTrajectories object_trajectories;
    for (dyno::TemporalObjectId tid0 : input->updated_states.objects) {
      // objects were involved with this frame
      if (tid0.frame_id == frame_id) {
        const dyno::PoseWithMotion state_W{estimator_->getDooPose(tid0),
                                           estimator_->getDooMotion(tid0)};

        object_trajectories[tid0.object_id].insertOrUpdate(tid0.frame_id,
                                                           timestamp, state_W);
      }
    }
    logObjectEntriesSafely(odometry_logger_, object_trajectories, gt_packets);
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to log object states k=" << frame_id << ": "
                 << e.what();
  }
  return true;
}

bool OutputTrajectory::logFullTrajectory() {
  if (!ground_truth_.valid()) {
    return false;
  }
  const std::optional<dyno::GroundTruthPacketMap> gt_packets =
      ground_truth_.access();

  // Files are written when the logger is destroyed (end of this scope), so
  // every failure below is caught: whatever was logged is still written
  EstimationLogger logger{"dynosam2_full"};

  // camera trajectory
  try {
    dyno::PoseTrajectory camera_trajectory;
    const VioGraph& vio_graph = estimator_->vioEstimator();
    for (const auto& k0 : vio_graph.getFrameIdStates()) {
      camera_trajectory.insert(k0, vio_graph.getTimestamp(k0),
                               vio_graph.getPose(k0));
    }
    logger.logCameraPose(camera_trajectory, gt_packets);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to log full camera trajectory: " << e.what();
  }

  // static map: the VIO graph's landmarks at the end of the run
  try {
    MapPointVector map_points;
    estimator_->getStaticMapPoints(map_points);
    logger.logMapPoints(estimator_->vioEstimator().currentFrameId(),
                        map_points);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to log the static map: " << e.what();
  }

  // object trajectories
  try {
    dyno::MultiObjectTrajectories object_trajectories;
    for (const auto& j : estimator_->getObjectIds()) {
      const DoGraph& do_graph = estimator_->doEstimator(j);
      auto& trajectory = object_trajectories[j];
      for (const auto& k0 : do_graph.getFrameIdStates()) {
        const dyno::PoseWithMotion state_W{do_graph.getPose(k0),
                                           do_graph.getMotion(k0)};
        trajectory.insert(k0, do_graph.getTimestamp(k0), state_W);
      }
    }
    const size_t num_failed =
        logObjectEntriesSafely(logger, object_trajectories, gt_packets);
    if (num_failed > 0) {
      LOG(ERROR) << num_failed
                 << " object entries could not be logged in the full "
                    "trajectory (see warnings above)";
    }
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to log full object trajectories: " << e.what();
  }

  return true;
}

}  // namespace dyno2
