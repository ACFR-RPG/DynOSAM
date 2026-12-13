#pragma once

#include <gtsam/nonlinear/NonlinearFactor.h>

#include <algorithm>

#include "dynosam2/common/Types.hpp"
#include "dynosam2/frontend/Frame.hpp"
#include "dynosam_common/SensorModels.hpp"
#include "dynosam_common/StructuredContainers.hpp"
#include "dynosam_opt/Map.hpp"
#include "dynosam_opt/NonlinearOptimizer.hpp"
#include "dynosam_sensors/Camera.hpp"
#include "dynosam_sensors/RGBDCamera.hpp"

namespace dyno2 {

struct StereoBaNodeTypes {
  using Measurement = dyno::StereoMeasurement;
  using ObjectNodeT = dyno::ObjectNodeBase<StereoBaNodeTypes>;
  using FrameNodeT = dyno::FrameNodeBase<StereoBaNodeTypes>;
  using LandmarkNodeT = dyno::LandmarkNodeBase<StereoBaNodeTypes>;
};

/// @brief A map only containing measurements and nodes ready for BA
/// does not store any state information as this is contained within the BAGraph
class StereoBaMap : public dyno::Map<StereoBaNodeTypes> {
  struct Private {};

 public:
  using This = StereoBaMap;
  using Base = Map<StereoBaNodeTypes>;
  DYNO_POINTER_TYPEDEFS(This)

  // Constructor is only usable by this class
  StereoBaMap(Private) {}

  static std::shared_ptr<This> create() {
    return std::make_shared<This>(Private());
  }
};

template <typename STATE>
class States {
 public:
  typedef STATE State;

  // TODO: remove state if not valid

  size_t numStates() const noexcept { return states_.size(); }

  bool stateExists(dyno::FrameId frame_id) const {
    return states_.exists(frame_id);
  }
  dyno::FrameId currentFrameId() const { return states_.rbegin()->first; }
  dyno::FrameId firstFrameId() const { return states_.begin()->first; }

  dyno::FrameId frameIdbyAge(size_t age) const {
    CHECK_LT(age, states_.size()) << "Age exceeds available states";
    auto iter = states_.rbegin();
    std::advance(iter, age);
    return iter->first;
  }

  /// @brief Get the state that is N (age) states before frame_id.
  /// @param frame_id
  /// @param age
  /// @param state
  /// @return
  bool stateByAge(dyno::FrameId frame_id, size_t age,
                  const State*& state) const {
    return stateByAgeImpl(states_, frame_id, age, state);
  }

  /**
   * @brief Get all frame ids (in order) associated with each state
   *
   * @return std::vector<dyno::FrameId>
   */
  std::vector<dyno::FrameId> getFrameIdStates() const {
    std::vector<dyno::FrameId> keys;
    keys.reserve(states_.size());

    std::transform(states_.begin(), states_.end(), std::back_inserter(keys),
                   [](const auto& pair) { return pair.first; });

    return keys;
  }

 protected:
  State& lastState() { return states_.rbegin()->second; }
  const State& lastState() const { return states_.rbegin()->second; }

  State& state(dyno::FrameId frame_id) { return states_[frame_id]; }
  const State& state(dyno::FrameId frame_id) const {
    return states_.at(frame_id);
  }

  bool stateByAge(dyno::FrameId frame_id, size_t age, State*& state) {
    return stateByAgeImpl(states_, frame_id, age, state);
  }

 private:
  template <typename StatesT, typename StatePtrT>
  static bool stateByAgeImpl(StatesT& states, dyno::FrameId frame_id,
                             size_t age, StatePtrT& state) {
    auto it = states.find(frame_id);
    if (it == states.end()) {
      return false;
    }

    for (size_t i = 0; i < age; ++i) {
      if (it == states.begin()) {
        return false;
      }
      --it;
    }

    state = &it->second;
    return true;
  }

 protected:
  gtsam::FastMap<dyno::FrameId, State> states_;
};

class BaGraph {
 public:
  DYNO_POINTER_TYPEDEFS(BaGraph)

  using FrameCovisibilities =
      dyno::FastUnorderedMap<dyno::FrameId, dyno::TrackletIds>;
  using Covisibilities =
      dyno::FastUnorderedMap<dyno::FrameId, FrameCovisibilities>;

  BaGraph(dyno::Camera::Ptr camera);
  virtual ~BaGraph() = default;

  /**
   * @brief If an observation has been turned into a measurement for the BA
   * graph, which (maybe) will included in the local BA problem
   *
   * @param frame_id
   * @param tracklet_id
   * @return true
   * @return false
   */
  bool hasMeasurement(dyno::FrameId frame_id,
                      dyno::TrackletId tracklet_id) const {
    // way faster to lookup by tracklet id
    auto lmk_node = observations_->getLandmark(tracklet_id);
    return lmk_node ? lmk_node->seenAtFrame(frame_id) : false;
  }

  inline bool hasMeasurement(const dyno::KeypointIdentifier& kpi) const {
    return this->hasMeasurement(kpi.frameId(), kpi.trackletId());
  }

  inline bool getMeasurement(const dyno::KeypointIdentifier& kpi,
                             StereoMeasurement& measurement) const {
    auto lmk_node = observations_->getLandmark(kpi.trackletId());
    if (!lmk_node) {
      return false;
    }

    return lmk_node->getMeasurement(kpi.frameId(), measurement);
  }

  inline bool removeMeasurement(const dyno::KeypointIdentifier& kpi) {
    // way faster to lookup by tracklet id
    auto lmk_node = observations_->getLandmark(kpi.trackletId());
    const auto fid = kpi.frameId();
    if (lmk_node && lmk_node->seenAtFrame(fid)) {
      lmk_node->remove(fid);
      return true;
    }
    return false;
  }

  inline bool getObservationFrames(dyno::TrackletId tracklet_id,
                                   std::vector<FrameId>& frames) const {
    auto lmk_node = observations_->getLandmark(tracklet_id);
    if (!lmk_node) {
      return false;
    }

    frames = lmk_node->getSeenFrameIds();
    return true;
  }

  /**
   * @brief Returns number of measurement frames (ie dyno2::Frame)
   *
   * NOTE: this is not the number of FrameNodes stored in the BA graph.
   *
   * @return size_t
   */
  size_t numFrames() const { return frames_.size(); }

  void setMeasurementSigma(double sigma) {
    CHECK_GT(sigma, 0);
    measurement_model_ = gtsam::noiseModel::Isotropic::Sigma(3, sigma);
  }

  gtsam::SharedGaussian getMeasurementModel() const {
    return measurement_model_;
  }

  // adds a measurement that exists in the Frame to the measurement graph,
  // indicating that it will be considered for BA!
  void addMeasurement(Frame::Ptr frame, dyno::TrackletId id);
  void addMeasurement(dyno::KeypointIdentifier id);
  void addMeasurements(const std::vector<dyno::KeypointIdentifier>& ids);
  // this is faster if all observations are for the same frame
  void addMeasurements(Frame::Ptr frame,
                       const std::vector<dyno::TrackletId>& ids);

 protected:
  inline Frame::Ptr getFrame(dyno::TemporalObjectId id) const {
    auto it = frames_.find(id);
    if (it == frames_.end()) {
      return nullptr;
    }
    return it->second;
  }

  template <typename FRAME>
  std::shared_ptr<FRAME> getFrameAs(dyno::TemporalObjectId id) const {
    Frame::Ptr frame = this->getFrame(id);
    return std::static_pointer_cast<FRAME>(frame);
  }

  inline void addStereoMeasurements(
      const dyno::StereoMeasurementStatusVector& measurements) {
    observations_->updateObservations(measurements);
  }

  inline StereoMeasurementStatus createStereoMeasurement(
      const Frame::Ptr& frame, dyno::TrackletId id) const {
    // debug check frame has measurement!?
    // TODO: observation model robust?
    StereoMeasurement stereo_measurement(frame->stereoPointById(id),
                                         measurement_model_);
    return StereoMeasurementStatus(stereo_measurement, frame->getFrameId(),
                                   frame->getTimestamp(), id,
                                   frame->getObjectId(), ReferenceFrame::LOCAL);
  }

  // TODO:
  //   inline StereoMeasurementCovariance computeStereoCovariance(
  //     double depth,
  //     double focal_length,
  //     double baseline,
  //     double keypoint_sigma,
  //     double depth_sigma)
  // {
  //     // Input uncertainty: [u_left, v_left, depth].
  //     Eigen::Matrix3d input_covariance =
  //         Eigen::Matrix3d::Zero();

  //     input_covariance(0, 0) = keypoint_sigma * keypoint_sigma;
  //     input_covariance(1, 1) = keypoint_sigma * keypoint_sigma;
  //     input_covariance(2, 2) = depth_sigma * depth_sigma;

  //     // Jacobian of [u_left, v_left, u_right] w.r.t.
  //     // [u_left, v_left, depth].
  //     Eigen::Matrix3d J = Eigen::Matrix3d::Zero();

  //     J(0, 0) = 1.0;
  //     J(1, 1) = 1.0;

  //     J(2, 0) = 1.0;
  //     J(2, 2) = focal_length * baseline / (depth * depth);

  //     // Propagate covariance.
  //     StereoMeasurementCovariance result;
  //     result.covariance = J * input_covariance * J.transpose();

  //     return result;
  // }
  // const double depth_sigma = min_depth_sigma + depth_uncertainty_scale *
  // depth; const double min_depth_sigma = 0.01;          // 1 cm const double
  // depth_uncertainty_scale = 0.01;  // 1% of depth

 protected:
  dyno::Camera::Ptr camera_;
  dyno::StereoCalibPtr K_stereo_;
  //! Represents measurements that have been accepted into the BA problem
  //! Not all keypoint observations, these are stored in Frame::Ptr
  StereoBaMap::Ptr observations_;

  std::set<dyno::FrameId> visible_frames_;

  //! Measurement model used when constructing measurements
  gtsam::SharedGaussian measurement_model_;
  //! All frames added so far. Holds all keypoints.
  //! We use a TemporalObjectId rather than a frame_id so we can use
  //! this same structure to hold ViFrames and DoFrames
  dyno::FastUnorderedMap<dyno::TemporalObjectId, Frame::Ptr> frames_;
  // dyno::FastUnorderedMap<dyno::FrameId, Frame::Ptr> frames_;
};

class BaProblemInterface {
 public:
  BaProblemInterface() = default;
  // NOTE: max iterations will only be used if setOptimisationTimeLimit has not
  // been set, otherwise the time-budget will be used
  NonlinearOptimizerSummary optimize(gtsam::Values& optimised_values,
                                     int max_iterations,
                                     bool verbose = false) const;

  void addFactor(gtsam::NonlinearFactor::shared_ptr factor);

  template <class DerivedFactor>
  void addFactor(const boost::shared_ptr<DerivedFactor>& factor) {
    graph_.push_back<DerivedFactor>(factor);
  }

  void insert(gtsam::Key j, const gtsam::Value& val);

  template <typename ValueType>
  inline void insert(gtsam::Key j, const ValueType& val) {
    values_.insert<ValueType>(j, val);
  }

  template <typename T>
  void addPrior(gtsam::Key key, const T& prior,
                const gtsam::SharedNoiseModel& model) {
    graph_.addPrior(key, prior, model);
  }

  // must perform at least min_iterations regardless of time budget
  bool setOptimisationTimeLimit(double time_limit_s, int min_iterations);
  bool isTimeLimitSet() const;
  void removeOptimisationTimeLimit();

  gtsam::NonlinearFactorGraph& getProblemGraph() { return graph_; }
  gtsam::Values& getProblemValues() { return values_; }

  void resetProblem();

 protected:
  dyno::NonlinearOptimizerOptions options_;

 private:
  std::unique_ptr<dyno::TimeBudgetOptimizationCallback> callback_{nullptr};
  gtsam::NonlinearFactorGraph graph_;
  gtsam::Values values_;
};

/// @brief Convenience struct to hold all observations and states together
/// @tparam STATE
template <typename STATE>
struct BaGraphStates : public BaGraph,
                       public States<STATE>,
                       public LandmarkMap {
  BaGraphStates(dyno::Camera::Ptr camera)
      : BaGraph(camera), States<STATE>(), LandmarkMap() {}

  bool mergeLandmark(dyno::TrackletId from_id, dyno::TrackletId to_id);

  inline States<STATE>& asStates() {
    return static_cast<States<STATE>&>(*this);
  }
  inline const States<STATE>& asStates() const {
    return static_cast<const States<STATE>&>(*this);
  }

  inline LandmarkMap& asLandmarkMap() {
    return static_cast<LandmarkMap&>(*this);
  }
  inline const LandmarkMap& asLandmarkMap() const {
    return static_cast<const LandmarkMap&>(*this);
  }

  /**
   * @brief Tracklets with a BA measurement at frame_id that are also
   * initialised in the map, sorted ascending.
   *
   * Reads the frame node's landmark set rather than scanning every landmark,
   * so the cost depends only on the observations at this frame (not on the
   * size of the map).
   *
   * @param frame_id
   * @param object_id background_label for static landmarks, otherwise the
   * object whose landmarks are requested
   * @return dyno::TrackletIds
   */
  dyno::TrackletIds observedMapTracklets(dyno::FrameId frame_id,
                                         dyno::ObjectId object_id) const;
};

template <typename STATE>
dyno::TrackletIds BaGraphStates<STATE>::observedMapTracklets(
    dyno::FrameId frame_id, dyno::ObjectId object_id) const {
  dyno::TrackletIds observed;
  if (!BaGraph::observations_->frameExists(frame_id)) {
    return observed;
  }

  const auto& frame_node = *BaGraph::observations_->getFrame(frame_id);
  const auto& landmarks = object_id == dyno::background_label
                              ? frame_node.staticLandmarks()
                              : frame_node.dynamicLandmarks(object_id);

  // keep only landmarks that have been initialised in the map
  observed.reserve(landmarks.size());
  for (const auto& lmk_node : landmarks) {
    const dyno::TrackletId tracklet_id = lmk_node->trackletId();
    if (this->landmarkExists(tracklet_id)) {
      observed.push_back(tracklet_id);
    }
  }
  std::sort(observed.begin(), observed.end());
  return observed;
}

/**
 * @brief Landmarks shared between each pair of frames in an optimisation
 * window.
 *
 * @param frames Window frames, ascending and unique.
 * @param observed_by_frame For each window frame, its observed map tracklets,
 * sorted ascending (see BaGraphStates::observedMapTracklets).
 * @return BaGraph::Covisibilities Shared tracklets keyed [later][earlier]. A
 * pair is present only if the two frames share at least one tracklet (no
 * self-edges).
 */
BaGraph::Covisibilities computeWindowCovisibilities(
    const std::vector<dyno::FrameId>& frames,
    const dyno::FastUnorderedMap<dyno::FrameId, dyno::TrackletIds>&
        observed_by_frame);

template <typename STATE>
bool BaGraphStates<STATE>::mergeLandmark(dyno::TrackletId from_id,
                                         dyno::TrackletId to_id) {
  // merge observations of this landmark
  if (!BaGraph::observations_->mergeLandmark(from_id, to_id)) {
    return false;
  }

  auto& map = this->asLandmarkMap();
  // we may have observations of this landmark but it may not yet be initalised
  // yet so we check!
  if (map.landmarkExists(from_id)) {
    map.removeLandmark(from_id);
  }
  return true;
}

}  // namespace dyno2
