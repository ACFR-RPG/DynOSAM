#include "dynosam2/common/OutputTrajectory.hpp"

#include <glog/logging.h>

namespace dyno2 {

OutputTrajectory::OutputTrajectory(const SlamBackend* estimator)
    : estimator_(CHECK_NOTNULL(estimator)),
      odometry_logger_("dynosam2_tracking") {}

void OutputTrajectory::setGroundTruth(
    const dyno::SharedGroundTruth& ground_truth) {
  ground_truth_ = ground_truth;
}
bool OutputTrajectory::logOdometries(const PublicationData::ConstPtr& input) {
  const dyno::FrameId frame_id = input->frame_id;
  const dyno::Timestamp timestamp = input->timestamp;
  LOG(INFO) << "In OutputTrajectory::logOdometries k=" << frame_id;

  if (!ground_truth_.valid()) {
    return false;
  }

  dyno::PoseTrajectory camera_trajectory;
  camera_trajectory.insert(frame_id, timestamp,
                           estimator_->getVioPose(frame_id));
  odometry_logger_.logCameraPose(frame_id, camera_trajectory,
                                 ground_truth_.access());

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
  odometry_logger_.logObjectTrajectory(frame_id, object_trajectories,
                                       ground_truth_.access());
  return true;
}

bool OutputTrajectory::logFullTrajectory() {
  if (!ground_truth_.valid()) {
    return false;
  }

  // build camera trajectory
  dyno::PoseTrajectory camera_trajectory;
  const VioGraph& vio_graph = estimator_->vioEstimator();
  const dyno::FrameIds vio_frames = vio_graph.getFrameIdStates();
  for (const auto& k0 : vio_frames) {
    camera_trajectory.insert(k0, vio_graph.getTimestamp(k0),
                             vio_graph.getPose(k0));
  }

  // build object trajectories
  dyno::MultiObjectTrajectories object_trajectories;
  const dyno::ObjectIds object_ids = estimator_->getObjectIds();
  for (const auto& j : object_ids) {
    const DoGraph& do_graph = estimator_->doEstimator(j);
    const dyno::FrameIds do_frames = do_graph.getFrameIdStates();

    auto& trajectory = object_trajectories[j];
    for (const auto& k0 : do_frames) {
      const dyno::PoseWithMotion state_W{do_graph.getPose(k0),
                                         do_graph.getMotion(k0)};
      trajectory.insert(k0, do_graph.getTimestamp(k0), state_W);
    }
  }

  {
    EstimationModuleLogger logger{"dynosam2_full"};
    logger.logCameraPose(camera_trajectory, ground_truth_.access());
    logger.logObjectTrajectory(object_trajectories, ground_truth_.access());
  }

  return true;
}

}  // namespace dyno2
