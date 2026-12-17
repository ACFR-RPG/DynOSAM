#pragma once

#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/ISAM2Params.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include <exception>
#include <optional>
#include <thread>
#include <unordered_map>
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
 * @brief Static (VIO) content of one keyframe handed to the full graph
 * (VioStager::commit): observations made at keyframes, the keyframe's state,
 * and an initial value for every landmark observed. Each update adds exactly
 * one new keyframe to the full graph (keyframe ids increase, so the IMU path
 * can link it to the previous one); every other keyframe it observes is
 * already there, so only this keyframe's state is sent. The stager does not
 * know which landmarks the full graph already has, so it sends a value for
 * each; the full graph uses it only for a landmark that is new to it.
 * Plain data: committed while a solve may run, applied when none does.
 */
struct VioFullGraphUpdate {
  struct Observation {
    dyno::KeypointIdentifier kpi;
    dyno::StereoMeasurement measurement;
  };
  std::vector<Observation> observations;
  //! initial value: landmark (m_W) of every landmark observed
  std::unordered_map<dyno::TrackletId, dyno::Landmark> landmarks;

  //! the keyframe this update is for (keyframe_state.frame_id) and its VIO
  //! state: initial value of its full-graph variables
  VioGraphState keyframe_state;
  //! IMU path (FullGraph::usingImu): the merged preintegration from the
  //! previous full-graph keyframe (imu->from()) to this keyframe, for the IMU
  //! factor linking them. Null for the first keyframe, and if a frame in
  //! between has no IMU measurements (a frontend failure on the IMU path)
  ImuError::Ptr imu;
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

  /// IMU path: every keyframe gets velocity and bias variables, linked to the
  /// previous keyframe by an IMU factor. A setting for the whole run, so set
  /// before the first keyframe is added (as VioGraph::addImu)
  void enableImu();
  inline bool usingImu() const { return with_imu_; }

  /// Queues a new VIO keyframe and its measurements for the next solve. Safe
  /// while a solve runs: it touches only the queue (applied in optimize(),
  /// see applyVioUpdate)
  void addVioUpdate(const VioFullGraphUpdate& update);

  inline bool needsFullGraphOptimisation() const {
    return needs_full_graph_opt_;
  }

  /// Rethrows, on the calling (frontend) thread, the exception of a failed
  /// solve (iSAM2 update failed after the weak-prior retry), so the pipeline
  /// shuts down gracefully. Does nothing otherwise
  void rethrowSolveFailure() const;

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

  /// Starts a solve in its own thread (only when none runs, after the last
  /// sync): applies the queued updates and takes a snapshot of vio_graph's
  /// trajectory for the solve's trajectory recovery
  void optimize(VioGraph* vio_graph);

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

  /// Adds a queued VIO update to update (the keyframe's state, priors if it
  /// is the first, the IMU factor from the previous keyframe with IMU, and the
  /// measurement factors at keyframes). Only from optimize(): it writes the
  /// states and landmark map the solve thread uses
  void applyVioUpdate(const VioFullGraphUpdate& vio_update,
                      IncrementalUpdate& update);

 private:
  /// The solve (own thread): iSAM2 update, write-back, recovery
  void optimizeImpl(IncrementalUpdate update,
                    TrajectoryRecovery::AbsRelPoseTrajectory snapshot);

  /// Handles iSAM2's indeterminant-system exception in a solve of update: a
  /// weak prior on the variable it names, counted (see the .cc for why)
  dyno::ErrorHandlingHooks indeterminantSystemHooks(
      const IncrementalUpdate& update);

  /// On the solve thread, after the iSAM2 update: recovers every frame of the
  /// snapshot (the VIO trajectory when the solve started) with the
  /// full-graph keyframes as the corrections, into sync_result_
  void recoverTrajectory(
      const TrajectoryRecovery::AbsRelPoseTrajectory& snapshot);

  /// Bringing a solve's result into the VIO graph takes two steps:
  ///  - recovery (solve thread, recoverTrajectory): every frame of the
  ///    snapshot taken when the solve started is recovered from the
  ///    corrected keyframes, and stored here;
  ///  - catch-up (frontend thread, synchronise): the stored frames are
  ///    copied in, and the frames that arrived during the solve (newer than
  ///    the snapshot, usually one or two) are recovered from the snapshot's
  ///    newest frame.
  /// Most of the work is in the recovery, so the sync is (almost) only copying
  struct SyncResult {
    //! newest frame of the snapshot (the VIO head when the solve started):
    //! frames after it are the ones the catch-up moves
    std::optional<dyno::FrameId> snapshot_head;
    //! the recovery: every frame from the first to snapshot_head
    TrajectoryRecovery::Result frames;
    //! IMU path: every keyframe's bias
    std::map<dyno::FrameId, ImuError::Bias> biases;
  };

  dyno::StereoCalibPtr K_stereo_;
  //! Cauchy loss parameter of the stereo factors, in whitened units: the same
  //! loss as the VIO window BA (VioGraphEstimator::cauchy_k_), so both graphs
  //! weight the same measurements the same way. (Was Huber with k = 0.01,
  //! which down-weighted almost every residual.)
  double cauchy_k_{1.0};
  std::atomic_bool is_running_full_opt_;
  std::atomic_bool has_update_;
  std::atomic_bool needs_full_graph_opt_;
  //! a failed solve's exception, set by the solve thread before it clears
  //! is_running_full_opt_ (see rethrowSolveFailure)
  std::exception_ptr solve_failure_;
  //! indeterminant systems handled with a weak prior (solve thread only)
  size_t num_indeterminant_systems_{0};
  //! the recovery's method: carries the frames along with the full-graph
  //! keyframes (PGO, 5 iterations, as before TrajectoryRecovery)
  TrajectoryRecovery::Ptr trajectory_recovery_;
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

  //! written by the solve thread before has_update_, read by synchronise
  SyncResult sync_result_;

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

  std::thread full_graph_opt_thread_;
};

}  // namespace dyno2
