#pragma once

#include <atomic>
#include <unordered_map>

#include "dynosam2/estimator/DoGraph.hpp"
#include "dynosam2/estimator/FullGraph.hpp"
#include "dynosam2/estimator/VioGraph.hpp"
#include "dynosam_common/Trajectories.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_sensors/Camera.hpp"

namespace dyno2 {

/// @brief Main estimator class, holding all current state information
class SlamBackend {
 public:
  DYNO_POINTER_TYPEDEFS(SlamBackend)
  SlamBackend(dyno::Camera::Ptr camera);

  const VioGraphEstimator& vioEstimator() const { return vio_estimator_; }
  VioGraphEstimator& vioEstimator() { return vio_estimator_; }

  DoGraphEstimator& allocateDoEstimator(dyno::ObjectId object_id);
  const DoGraphEstimator& doEstimator(dyno::ObjectId object_id) const {
    return object_estimators_.at(object_id);
  }
  DoGraphEstimator& doEstimator(dyno::ObjectId object_id) {
    return object_estimators_.at(object_id);
  }

  bool hasObjectEstimator(dyno::ObjectId object_id) const;

  /// @brief Get all the ObjectId's seen
  /// @return
  dyno::ObjectIds getObjectIds() const;

  const gtsam::Pose3& getVioPose(dyno::FrameId frame_id) const;

  /// @brief Get the full Vio (Nav) State in W represented by a PoseVelocity3
  /// @param frame_id
  /// @return PoseVelocity3
  PoseVelocity3 getVioPoseVelocity(dyno::FrameId frame_id) const;

  /// @brief Get the object pose in W
  /// @param id
  /// @return
  const gtsam::Pose3& getDoPose(dyno::TemporalObjectId id) const;

  /// @brief Get the motion for object j in W from k-1 to k.
  /// @param id
  /// @return
  dyno::Motion3ReferenceFrame getDoMotion(dyno::TemporalObjectId id) const;

  /**
   * @brief Body velocity of object j at k (see DoGraph::getBodyVelocity).
   *
   * @param id object j and frame k
   * @param velocity_L [out] angular [rad/s] and linear [m/s] velocity, in the
   * object frame L
   * @param span states back to difference over (DoGraph::getBodyVelocity)
   * @return false if there is none (e.g. at an anchor keyframe)
   */
  bool getDoBodyVelocity(dyno::TemporalObjectId id, Velocity3& velocity_L,
                         size_t span = 1) const;

  /**
   * @brief Odometry of object j at k: pose, motion, body velocity and
   * timestamp, from its DoGraph.
   *
   * @param id object j and frame k (must have a state)
   * @return ObjectOdometry the velocity is zero if there is none (e.g. at an
   * anchor keyframe)
   */
  ObjectOdometry getDoOdometry(dyno::TemporalObjectId id) const;

  /**
   * @brief The object's current map: its landmarks in the object frame L
   * (DoGraph::getMap).
   *
   * @param object_id object j
   * @param m_L [out] landmarks in L
   */
  void getDoMap(dyno::ObjectId object_id, gtsam::Point3Vector& m_L) const;

  bool isCameraKeyframe(dyno::FrameId frame_id) const;

  bool isObjectKeyframe(dyno::TemporalObjectId id,
                        dyno::DoKeyframeType& keyframe_type) const;

  const dyno::PoseWithMotion& getDoEntry(dyno::TemporalObjectId id) const;

  // get all landmarks for all objects
  size_t getMapPoints(MapPointVector& map_points) const;

  /// @brief Get static landmarks and object landmarks for requesed objects
  /// @param map_points
  /// @param objects
  /// @return
  size_t getMapPoints(MapPointVector& map_points,
                      const dyno::ObjectIds& objects) const;

  size_t getStaticMapPoints(MapPointVector& map_points) const;

  // all VoStates should have a timestamp?

  //! full graph, for the stagers' commit (single-threaded only)
  FullGraph& fullGraph() { return full_estimator_; }

  inline bool needsFullGraphOptimisation() const {
    return full_estimator_.needsFullGraphOptimisation();
  }

  inline bool isRunningFullGraphOptimisation() const {
    return full_estimator_.isRunningFullGraphOptimisation();
  }

  /// See FullGraph::rethrowSolveFailure
  inline void rethrowFullGraphFailure() const {
    full_estimator_.rethrowSolveFailure();
  }

  inline bool updateAvaialbleFromFullGraph() const {
    return full_estimator_.isUpdateAvailable();
  }

  void startFullGraphOptimisation() {
    full_estimator_.optimize(&vio_estimator_);
  }

  bool synchroniseRealtimeAndFullGraph(UpdatedStates& involved_states);

 private:
  dyno::Camera::Ptr camera_;
  //! Local realtime vio estimator and holder of all valid states
  VioGraphEstimator vio_estimator_;
  FullGraph full_estimator_;
  std::unordered_map<dyno::ObjectId, DoGraphEstimator> object_estimators_;
};

};  // namespace dyno2
