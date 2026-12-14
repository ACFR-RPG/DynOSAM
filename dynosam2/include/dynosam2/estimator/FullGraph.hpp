#pragma once

#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/ISAM2Params.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

#include "dynosam2/estimator/BaGraph.hpp"
#include "dynosam2/estimator/DoGraph.hpp"
#include "dynosam2/estimator/TrajectoryRecovery.hpp"
#include "dynosam2/estimator/VioGraph.hpp"

namespace dyno2 {

struct FullGraphState {
  typedef std::unordered_map<dyno::ObjectId, DOGraphState> DOGraphStateMap;

  std::optional<VioGraphState> vio_state{std::nullopt};
  std::optional<DOGraphStateMap> do_graph_states{std::nullopt};
};

typedef std::unordered_map<dyno::ObjectId, DoGraph*> DoGraphPtrMap;

/**
 * @brief Static (VIO) content of one frame handed to the full graph
 * (VioStager::commit): observations made at keyframes, plus initial values,
 * one per variable, for every keyframe and landmark they observe. The stager
 * does not know what the full graph already has, so it sends a value for
 * each; the full graph uses it only for a variable that is new to it.
 * Plain data: the full graph does not read the VIO graph.
 */
struct VioFullGraphUpdate {
  struct Observation {
    dyno::KeypointIdentifier kpi;
    dyno::StereoMeasurement measurement;
  };
  std::vector<Observation> observations;
  //! initial value: state of every keyframe observed
  std::unordered_map<dyno::FrameId, VioGraphState> keyframe_states;
  //! initial value: landmark (m_W) of every landmark observed
  std::unordered_map<dyno::TrackletId, dyno::Landmark> landmarks;
};

template <typename STATE>
class KeyframeStates : public States<STATE> {
 public:
  using Base = States<STATE>;

  using Base::lastState;
  using Base::state;
  using Base::stateByAge;

  auto begin() { return this->states_.begin(); }
  auto end() { return this->states_.end(); }

  auto begin() const { return this->states_.begin(); }
  auto end() const { return this->states_.end(); }
};

/**
 * @brief Solves the full Dynamic SLAM problem via incremental inference using
 * iSAM2
 *
 */
class FullGraph : public States<FullGraphState>, public LandmarkMap {
 public:
  FullGraph(dyno::Camera::Ptr camera);
  ~FullGraph();

  /// Adds static observations at keyframes (and new keyframes/landmarks) to
  /// the next update. Not thread safe: call only when no solve runs.
  void addVioUpdate(const VioFullGraphUpdate& update);

  inline bool needsFullGraphOptimisation() const {
    return needs_full_graph_opt_;
  }

  inline bool isRunningFullGraphOptimisation() const {
    return is_running_full_opt_;
  }

  inline bool isUpdateAvailable() const {
    return has_update_ && !is_running_full_opt_;
  }

  bool synchronise(VioGraph* vio_graph, const DoGraphPtrMap& do_graphs,
                   UpdatedStates& involved_states);

  // optimizes in own thread
  void optimize();

 private:
  /// @brief Incremental bundle to be added to the smoother as part of a single
  /// update
  struct IncrementalUpdate {
    // States that are involved in this bundle
    UpdatedStates new_states;
    std::vector<KeypointIdentifier> new_lmks;
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
  };

  bool getVioState(const dyno::FrameId fid, VioGraphState*& state);
  // bool getDoState(const dyno::TemporalObjectId& tid, DOGraphState*& state);

 private:
  // NOTE: we take the update by COPY so we can continue modify the (next)
  // latest update asynchronously!
  void optimizeImpl(IncrementalUpdate update);

  dyno::StereoCalibPtr K_stereo_;
  std::atomic_bool is_running_full_opt_;
  std::atomic_bool has_update_;
  std::atomic_bool needs_full_graph_opt_;
  std::unique_ptr<gtsam::ISAM2> isam_;

  // Current incremental bundle that will be added to the optimizer upon next
  // call to optimize
  IncrementalUpdate update_;

  //! Quick look up for Vio states (ie keyframes) that have been optimised
  //! Pointer to valid VioGraphState held in FullGraphState of the same frame
  //! and includes vector of static landmarks that have been optimised
  struct VioGraphStates : public KeyframeStates<VioGraphState*> {
    TrackletIds lmks;
  };
  VioGraphStates vio_states_;
  //! carries the VIO frames along with the full-graph keyframes at sync
  //! (PGO, 5 iterations, as before TrajectoryRecovery)
  TrajectoryRecovery::Ptr trajectory_recovery_;

  std::thread full_graph_opt_thread_;
};

}  // namespace dyno2
