#include "dynosam2/estimator/SlamBackend.hpp"

namespace dyno2 {

SlamBackend::SlamBackend(dyno::Camera::Ptr camera)
    : camera_(camera),
      vio_estimator_(camera),
      full_estimator_(camera_),
      object_estimators_() {}

DoGraphEstimator& SlamBackend::allocateDoEstimator(dyno::ObjectId object_id) {
  CHECK(!hasObjectEstimator(object_id));
  object_estimators_.try_emplace(object_id, camera_, object_id);
  return object_estimators_.at(object_id);
}

dyno::ObjectIds SlamBackend::getObjectIds() const {
  std::vector<dyno::ObjectId> keys;
  keys.reserve(object_estimators_.size());

  std::transform(object_estimators_.begin(), object_estimators_.end(),
                 std::back_inserter(keys),
                 [](const auto& pair) { return pair.first; });

  return keys;
}

bool SlamBackend::hasObjectEstimator(dyno::ObjectId object_id) const {
  return object_estimators_.find(object_id) != object_estimators_.end();
}

const gtsam::Pose3& SlamBackend::getVioPose(dyno::FrameId frame_id) const {
  return vio_estimator_.getPose(frame_id);
}

PoseVelocity3 SlamBackend::getVioPoseVelocity(dyno::FrameId frame_id) const {
  return vio_estimator_.getVioPoseVelocity(frame_id);
}

const gtsam::Pose3& SlamBackend::getDoPose(dyno::TemporalObjectId id) const {
  CHECK(hasObjectEstimator(id.object_id));
  return object_estimators_.at(id.object_id).getPose(id.frame_id);
}

dyno::Motion3ReferenceFrame SlamBackend::getDoMotion(
    dyno::TemporalObjectId id) const {
  CHECK(hasObjectEstimator(id.object_id));
  return object_estimators_.at(id.object_id).getMotion(id.frame_id);
}

bool SlamBackend::getDoBodyVelocity(dyno::TemporalObjectId id,
                                    Velocity3& velocity_L, size_t span) const {
  CHECK(hasObjectEstimator(id.object_id));
  return object_estimators_.at(id.object_id)
      .getBodyVelocity(id.frame_id, velocity_L, span);
}

ObjectOdometry SlamBackend::getDoOdometry(dyno::TemporalObjectId id) const {
  CHECK(hasObjectEstimator(id.object_id));
  const DoGraphEstimator& do_graph = object_estimators_.at(id.object_id);

  ObjectOdometry odometry;
  odometry.object_id = id.object_id;
  odometry.timestamp = do_graph.getTimestamp(id.frame_id);
  odometry.L_W_k = do_graph.getPose(id.frame_id);
  odometry.H_W_km1_k = do_graph.getMotion(id.frame_id);
  // stays zero if there is no velocity at k
  do_graph.getBodyVelocity(id.frame_id, odometry.velocity_L);
  return odometry;
}

void SlamBackend::getDoMap(dyno::ObjectId object_id,
                           gtsam::Point3Vector& m_L) const {
  CHECK(hasObjectEstimator(object_id));
  object_estimators_.at(object_id).getMap(m_L);
}

bool SlamBackend::isCameraKeyframe(dyno::FrameId frame_id) const {
  return vio_estimator_.isKeyframe(frame_id);
}

bool SlamBackend::isObjectKeyframe(dyno::TemporalObjectId id,
                                   dyno::DoKeyframeType& keyframe_type) const {
  CHECK(hasObjectEstimator(id.object_id));
  keyframe_type =
      object_estimators_.at(id.object_id).keyframeStatus(id.frame_id);
  return keyframe_type != dyno::DoKeyframeType::NonKeyFrame;
}

size_t SlamBackend::getMapPoints(MapPointVector& map_points) const {
  vio_estimator_.getMapPoints(map_points);

  for (const auto& [object_id, estimator] : object_estimators_) {
    MapPointVector object_map_points;
    estimator.getMapPoints(estimator.currentFrameId(), object_map_points);

    map_points.insert(map_points.end(), object_map_points.begin(),
                      object_map_points.end());
  }
  return map_points.size();
}

size_t SlamBackend::getStaticMapPoints(MapPointVector& map_points) const {
  return getMapPoints(map_points, dyno::ObjectIds{});
}

size_t SlamBackend::getMapPoints(MapPointVector& map_points,
                                 const dyno::ObjectIds& objects) const {
  vio_estimator_.getMapPoints(map_points);

  for (auto object_id : objects) {
    const DoGraphEstimator& estimator = object_estimators_.at(object_id);

    MapPointVector object_map_points;
    estimator.getMapPoints(estimator.currentFrameId(), object_map_points);
    map_points.insert(map_points.end(), object_map_points.begin(),
                      object_map_points.end());
  }
  return map_points.size();
}

bool SlamBackend::synchroniseRealtimeAndFullGraph(
    UpdatedStates& involved_states) {
  CHECK(!isRunningFullGraphOptimisation())
      << "Cannot sync while running opimisation";

  DoGraphPtrMap do_graphs;
  for (auto& [object_id, do_graph] : object_estimators_) {
    do_graphs[object_id] = &do_graph;
  }

  return full_estimator_.synchronise(&vio_estimator_, do_graphs,
                                     involved_states);
}

}  // namespace dyno2
