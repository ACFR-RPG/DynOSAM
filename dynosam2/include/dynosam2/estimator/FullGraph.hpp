#pragma once

#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/ISAM2Params.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "dynosam2/estimator/BaGraph.hpp"
#include "dynosam2/estimator/DoGraph.hpp"
#include "dynosam2/estimator/TrajectoryRecovery.hpp"
#include "dynosam2/estimator/VioGraph.hpp"
#include "dynosam_opt/IncrementalOptimization.hpp"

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

  //! the keyframe this update is for (its state is in keyframe_states)
  dyno::FrameId keyframe{0};
  //! IMU path: the keyframe always enters the full graph with velocity and
  //! bias variables, linked to the previous full-graph keyframe (imu_from) by
  //! an IMU factor on imu (the merged preintegration imu_from -> keyframe).
  //! imu is null if a frame in between has no IMU measurements
  bool with_imu{false};
  std::optional<dyno::FrameId> imu_from;
  ImuError::Ptr imu;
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

  /// Queues a new VIO keyframe and its measurements for the next solve. Safe
  /// while a solve runs: it touches only the queue (applied in optimize(),
  /// see applyVioUpdate)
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

  /// Newest keyframe handed to the full graph, queued or applied (none
  /// before the first update)
  std::optional<dyno::FrameId> lastKeyframe() const { return last_keyframe_; }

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

  /// Adds a queued VIO update to update (the keyframe's state, priors if it
  /// is the first, the IMU factor from the previous keyframe with IMU, and the
  /// measurement factors at keyframes). Only from optimize(): it writes the
  /// states and landmark map the solve thread uses
  void applyVioUpdate(const VioFullGraphUpdate& vio_update,
                      IncrementalUpdate& update);
  // bool getDoState(const dyno::TemporalObjectId& tid, DOGraphState*& state);

 private:
  // NOTE: we take the update by COPY so we can continue modify the (next)
  // latest update asynchronously!
  void optimizeImpl(IncrementalUpdate update);

  /// Handles iSAM2's indeterminant-system exception in a solve of update: a
  /// weak prior on the variable it names, counted (see the .cc for why)
  dyno::ErrorHandlingHooks indeterminantSystemHooks(
      const IncrementalUpdate& update);

  dyno::StereoCalibPtr K_stereo_;
  //! Cauchy loss parameter of the stereo factors, in whitened units: the same
  //! loss as the VIO window BA (VioGraphEstimator::cauchy_k_), so both graphs
  //! weight the same measurements the same way. (Was Huber with k = 0.01,
  //! which down-weighted almost every residual.)
  double cauchy_k_{1.0};
  std::atomic_bool is_running_full_opt_;
  std::atomic_bool has_update_;
  std::atomic_bool needs_full_graph_opt_;
  //! indeterminant systems handled with a weak prior (solve thread only)
  size_t num_indeterminant_systems_{0};
  std::unique_ptr<gtsam::ISAM2> isam_;

  //! VIO updates committed since the last solve started, applied (in order)
  //! at the start of the next solve, when no solve runs. Needed because
  //! commits happen while a solve runs: applying them directly raced with the
  //! solve thread on the states, landmark map and iSAM2
  std::vector<VioFullGraphUpdate> queued_vio_updates_;
  //! newest keyframe committed (queued or applied), and how many keyframes
  //! have been committed (read and written only by the committing thread)
  std::optional<dyno::FrameId> last_keyframe_;
  size_t num_keyframes_committed_{0};

  //! Quick look up for Vio states (ie keyframes) that have been optimised
  //! Pointer to valid VioGraphState held in FullGraphState of the same frame
  //! and includes vector of static landmarks that have been optimised
  struct VioGraphStates : public KeyframeStates<VioGraphState*> {
    TrackletIds lmks;
  };
  VioGraphStates vio_states_;
  //! IMU path: every keyframe has velocity and bias variables (each enters
  //! through its own commit, see VioStager::commit), synchronised with its
  //! pose
  bool with_imu_{false};
  //! carries the VIO frames along with the full-graph keyframes at sync
  //! (PGO, 5 iterations, as before TrajectoryRecovery)
  TrajectoryRecovery::Ptr trajectory_recovery_;

  std::thread full_graph_opt_thread_;
};

}  // namespace dyno2
