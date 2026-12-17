#include "dynosam2/estimator/FullGraph.hpp"

#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/nonlinear/ISAM2Result.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/StereoFactor.h>

#include <stdexcept>

#include "dynosam_common/Exceptions.hpp"
#include "dynosam_common/utils/TimingStats.hpp"
#include "dynosam_opt/FactorGraphTools.hpp"
#include "dynosam_opt/IncrementalOptimization.hpp"
#include "dynosam_opt/Symbols.hpp"
#include "dynosam_sensors/RGBDCamera.hpp"

namespace dyno2 {

using GenericStereoFactor =
    gtsam::GenericStereoFactor<gtsam::Pose3, dyno::Landmark>;

FullGraph::FullGraph(dyno::Camera::Ptr camera)
    : K_stereo_(dyno::RGBDCamera::Calibration(camera)),
      is_running_full_opt_(false),
      has_update_(false),
      needs_full_graph_opt_(false),
      trajectory_recovery_([] {
        PgoTrajectoryRecovery::PgoParams pgo_params;
        pgo_params.max_iterations = 5;
        return std::make_shared<PgoTrajectoryRecovery>(pgo_params);
      }()),
      isam_([] {
        gtsam::ISAM2Params params;
        params.evaluateNonlinearError = true;
        params.relinearizeThreshold = 0.01;
        params.relinearizeSkip = 1;
        return std::make_unique<gtsam::ISAM2>(params);
      }()) {}

FullGraph::~FullGraph() {
  if (full_graph_opt_thread_.joinable()) {
    full_graph_opt_thread_.join();
  }
}

void FullGraph::enableImu() {
  CHECK(!last_keyframe_)
      << "enableImu must be called before the first keyframe";
  with_imu_ = true;
}

void FullGraph::addVioUpdate(const VioFullGraphUpdate& vio_update) {
  // Queue only. Commits happen every frame, also while a solve runs, and the
  // solve thread uses the states, landmark map and iSAM2: changing those here
  // was a data race (e.g. inserting into the landmark flat map can move every
  // element while the solve thread writes optimised values into it)
  const dyno::FrameId keyframe = vio_update.keyframe_state.frame_id;
  if (last_keyframe_) {
    CHECK_GT(keyframe, *last_keyframe_);
  }
  queued_vio_updates_.push_back(vio_update);
  last_keyframe_ = keyframe;
  num_keyframes_committed_++;

  // ask for a solve once there are a few keyframes
  if (num_keyframes_committed_ > 3) {
    needs_full_graph_opt_ = true;
  }
}

void FullGraph::applyVioUpdate(const VioFullGraphUpdate& vio_update,
                               IncrementalUpdate& update) {
  // 1. A new keyframe: VIO keyframe ids increase monotonically
  const VioGraphState& keyframe_state = vio_update.keyframe_state;
  const dyno::FrameId keyframe = keyframe_state.frame_id;
  const bool is_first_keyframe = states_.empty();
  // the previous full-graph keyframe (updates are applied in order)
  std::optional<dyno::FrameId> previous_keyframe;
  if (!is_first_keyframe) {
    previous_keyframe = currentFrameId();
    CHECK_GT(keyframe, *previous_keyframe);
  }
  // an IMU link without the IMU path means the graphs disagree on the setting
  CHECK(with_imu_ || !vio_update.imu)
      << "IMU factor for keyframe " << keyframe
      << " but the full graph is not using the IMU (see enableImu)";
  const gtsam::Symbol x_sym = dyno::IdSymbol('x', keyframe),
                      v_sym = dyno::IdSymbol('v', keyframe),
                      b_sym = dyno::IdSymbol('b', keyframe);

  // 2. Its state, from the VIO estimate: pose, and with IMU velocity and bias
  states_[keyframe].vio_state.emplace(keyframe_state);
  update.new_states.vo.push_back(keyframe);
  update.new_values.insert(x_sym, keyframe_state.pose_W);
  if (with_imu_) {
    update.new_values.insert(v_sym, keyframe_state.velocity_W.linear);
    update.new_values.insert(b_sym, keyframe_state.bias);
  }

  if (is_first_keyframe) {
    // 3. First keyframe: priors fixing the gauge (pose tight; with IMU,
    // velocity and bias weak)
    update.new_factors.addPrior<gtsam::Pose3>(
        x_sym, keyframe_state.pose_W,
        gtsam::noiseModel::Isotropic::Sigma(6u, 0.00001));
    if (with_imu_) {
      // weak, at the VIO estimate (hand-set sigmas: velocity as the window's
      // prior, bias loose)
      update.new_factors.addPrior<gtsam::Vector3>(
          v_sym, keyframe_state.velocity_W.linear,
          gtsam::noiseModel::Isotropic::Sigma(3u, 0.3));
      update.new_factors.addPrior<ImuError::Bias>(
          b_sym, keyframe_state.bias,
          gtsam::noiseModel::Diagonal::Sigmas(
              (gtsam::Vector6() << gtsam::Vector3::Constant(0.1),
               gtsam::Vector3::Constant(0.01))
                  .finished()));
    }
  } else if (with_imu_) {
    // 4. With IMU: the IMU factor from the previous keyframe. Every frame
    // carries its IMU measurements in VIO mode, so a missing link is a
    // frontend failure
    // (thrown, not CHECKed: the pipeline catches it and the node shuts down
    // cleanly)
    if (!vio_update.imu) {
      DYNO_THROW_MSG(dyno::DynosamException)
          << "No IMU link into full-graph keyframe " << keyframe
          << " in VIO mode (frontend failure)";
    }
    const dyno::FrameId from = vio_update.imu->from();
    CHECK_EQ(from, *previous_keyframe);
    CHECK_EQ(vio_update.imu->to(), keyframe);
    CHECK(stateExists(from));
    update.new_factors.emplace_shared<gtsam::CombinedImuFactor>(
        dyno::IdSymbol('x', from), dyno::IdSymbol('v', from), x_sym, v_sym,
        dyno::IdSymbol('b', from), b_sym, vio_update.imu->getPim());
  }

  // 5. Measurement factors: only at keyframes in the full graph (this one or
  // earlier ones); any other measurement is dropped
  size_t num_dropped = 0;
  for (const VioFullGraphUpdate::Observation& observation :
       vio_update.observations) {
    const dyno::KeypointIdentifier& kpi = observation.kpi;
    const dyno::FrameId fid = kpi.frameId();
    if (!stateExists(fid)) {
      num_dropped++;
      continue;
    }

    auto [measurement, model] = observation.measurement;
    model = dyno::factor_graph_tools::robustifyCauchy(cauchy_k_, model);
    const dyno::TrackletId tid = kpi.trackletId();
    const gtsam::Symbol lmk_sym = dyno::IdSymbol('l', tid);
    update.new_factors.emplace_shared<GenericStereoFactor>(
        measurement, model, dyno::IdSymbol('x', fid), lmk_sym, K_stereo_);

    // a landmark new to the full graph, with its initial value
    if (!this->landmarkExists(tid)) {
      CHECK(!isam_->valueExists(lmk_sym) && !update.new_values.exists(lmk_sym));
      const auto lmk_it = vio_update.landmarks.find(tid);
      CHECK(lmk_it != vio_update.landmarks.end())
          << "No initial value for landmark " << tid;
      update.new_values.insert(lmk_sym, lmk_it->second);
      update.new_lmks.push_back(kpi);
      this->setLandmark(tid, lmk_it->second);
    }
  }
  LOG(INFO) << "Full graph: new keyframe " << keyframe << " with "
            << vio_update.observations.size() - num_dropped << " measurements ("
            << num_dropped << " dropped)";
}

bool FullGraph::synchronise(VioGraph* vio_graph, const DoGraphPtrMap&,
                            UpdatedStates& involved_states) {
  // The catch-up step (see SyncResult): the solve thread has recovered the
  // snapshot's frames (recoverTrajectory) and refined the landmark map; this
  // copies them in and moves the frames that arrived during the solve
  dyno::utils::ChronoTimingStats opt_t("full_graph.sync");
  if (!sync_result_.snapshot_head) {
    LOG(WARNING) << "No states to sync!";
    has_update_ = false;
    return false;
  }
  const dyno::FrameId h = *sync_result_.snapshot_head;
  const dyno::FrameId vio_head = vio_graph->currentFrameId();
  CHECK_LE(h, vio_head);

  // 1. copy the recovered frames, keyframe biases and landmarks (TODO: every
  // frame and landmark: O(trajectory length), see the TODO in optimize)
  for (const auto& entry : sync_result_.frames) {
    vio_graph->setPose(entry.frame_id, entry.data.pose);
    vio_graph->setVelocity(entry.frame_id, entry.data.velocity);
    involved_states.vo.push_back(entry.frame_id);
  }
  for (const auto& [k0, bias] : sync_result_.biases) {
    vio_graph->setBias(k0, bias);
  }
  // (no solve runs, so the full graph's landmark map can be read)
  for (const auto& [tid, m_W] : static_cast<const LandmarkMap&>(*this)) {
    vio_graph->setLandmark(tid, m_W);
  }

  // 2. the frames that arrived during the solve (after h, usually one or two)
  // are recovered the same way, anchored at the recovered h: chained on with
  // their relative poses, velocities from the recovered poses. (Moving them
  // rigidly with h's correction and rotating their VIO velocities instead
  // made the IMU path diverge on parking_lot: VO lost after ~230 frames)
  if (vio_head > h) {
    TrajectoryRecovery::Corrections corrections;
    corrections.poses[h] = sync_result_.frames.at(h).pose;
    corrections.velocities[h] = sync_result_.frames.at(h).velocity;
    const TrajectoryRecovery::Result caught_up = trajectory_recovery_->recover(
        vio_graph->trajectory(h, vio_head), corrections);
    for (const auto& entry : caught_up) {
      if (entry.frame_id == h) {
        continue;  // already copied
      }
      vio_graph->setPose(entry.frame_id, entry.data.pose);
      vio_graph->setVelocity(entry.frame_id, entry.data.velocity);
      involved_states.vo.push_back(entry.frame_id);
    }
  }
  VLOG(10) << "Full graph sync: " << sync_result_.frames.size()
           << " recovered frames, " << vio_head - h
           << " caught up after k=" << h << ", " << numLandmarks()
           << " landmarks";

  sync_result_ = SyncResult();
  has_update_ = false;
  return true;
}

void FullGraph::recoverTrajectory(
    const TrajectoryRecovery::AbsRelPoseTrajectory& snapshot) {
  // The recovery step (see SyncResult), on the solve thread: every frame of
  // the snapshot taken when the solve started (optimize), from the first
  // frame to the head then, recovered with the full-graph keyframes as the
  // corrections (frames after the newest keyframe are chained on)
  dyno::utils::ChronoTimingStats recover_t("full_graph.recover");
  CHECK_EQ(snapshot.minFrame(), vio_states_.firstFrameId());

  TrajectoryRecovery::Corrections corrections;
  for (auto [k0, vio_state] : vio_states_) {
    corrections.poses[k0] = vio_state->pose_W;
    // IMU path: linear velocity from the full graph (angular is not
    // estimated: the VIO graph's is kept), and the bias goes to the sync
    if (with_imu_) {
      Velocity3 v_W = snapshot.at(k0).v_W;
      v_W.linear = vio_state->velocity_W.linear;
      corrections.velocities[k0] = v_W;
      sync_result_.biases[k0] = vio_state->bias;
    }
  }

  sync_result_.frames = trajectory_recovery_->recover(snapshot, corrections);
  sync_result_.snapshot_head = snapshot.maxFrame();
}

void FullGraph::rethrowSolveFailure() const {
  // set by the solve thread before it clears is_running_full_opt_
  if (!is_running_full_opt_ && solve_failure_) {
    std::rethrow_exception(solve_failure_);
  }
}

void FullGraph::optimize(VioGraph* vio_graph) {
  // only called once the previous solve has finished: this join does not wait
  CHECK(!is_running_full_opt_) << "Full graph solve started while one runs";
  // the previous solve's result must have been synchronised (its sync result
  // is overwritten by this solve)
  CHECK(!has_update_) << "Full graph solve started before the last sync";
  if (full_graph_opt_thread_.joinable()) {
    full_graph_opt_thread_.join();
  }
  // no solve runs: build this solve's update from the VIO updates committed
  // since the last one
  IncrementalUpdate update;
  for (const VioFullGraphUpdate& vio_update : queued_vio_updates_) {
    applyVioUpdate(vio_update, update);
  }
  queued_vio_updates_.clear();

  // TODO: the snapshot (and the copy in synchronise) is O(trajectory length)
  // on the frontend thread: about 1.3 us per frame on the desktop (0.7 ms at
  // 1200 frames), small now but unbounded on long runs. Possible fix: the VIO
  // graph marks frames written by anything but the sync, the full graph keeps
  // its last snapshot and copies only those; the sync writes a fixed budget
  // of recovered frames per frame, newest first.
  // snapshot of the VIO graph's trajectory now (its most recent estimate of
  // every frame: window BA and earlier syncs included), the input of the
  // recovery on the solve thread, which cannot read the VIO graph
  TrajectoryRecovery::AbsRelPoseTrajectory snapshot;
  {
    dyno::utils::ChronoTimingStats snapshot_t("full_graph.snapshot");
    snapshot = vio_graph->trajectory(vio_graph->firstFrameId(),
                                     vio_graph->currentFrameId());
  }

  LOG(INFO) << "Starting Full Graph opt!";
  is_running_full_opt_ = true;
  // cleared here, not when the solve finishes: a keyframe committed during
  // the solve asks for the next one
  needs_full_graph_opt_ = false;
  // launch thread
  // (an exception escaping a std::thread terminates the process: a failed
  // solve's exception is kept and rethrown on the frontend thread, see
  // rethrowSolveFailure, so the pipeline shuts down and writes its outputs)
  full_graph_opt_thread_ = std::thread(
      [this](IncrementalUpdate update,
             TrajectoryRecovery::AbsRelPoseTrajectory snapshot) {
        try {
          optimizeImpl(std::move(update), std::move(snapshot));
        } catch (const std::exception& e) {
          LOG(ERROR) << e.what();
          solve_failure_ = std::current_exception();
          is_running_full_opt_ = false;
        }
      },
      std::move(update), std::move(snapshot));
}

dyno::ErrorHandlingHooks FullGraph::indeterminantSystemHooks(
    const IncrementalUpdate& update) {
  // iSAM2 can be brittle: a variable that is only weakly constrained (e.g. a
  // landmark whose observations the robust loss almost ignores) makes the
  // linear system indeterminant. iSAM2 has already added the update's factors
  // and values when it throws, so the update cannot simply be skipped:
  // instead a weak prior on that variable, at its current value, and the
  // update is retried from the smoother's backup (IncrementalInterface).
  // Counted and logged rather than ignored: frequent occurrences (e.g. from
  // bad or too few map matches) indicate an unstable problem
  dyno::ErrorHandlingHooks hooks("FullGraph");
  hooks.handle_ils_exception = [this, &update](const gtsam::Values& values,
                                               gtsam::Key key) {
    num_indeterminant_systems_++;
    const gtsam::Symbol symbol(key);
    LOG(WARNING) << "Full graph: indeterminant system near "
                 << dyno::DynosamKeyFormatter(key) << ", weak prior added ("
                 << num_indeterminant_systems_ << " so far)";

    // current value: from this update if the variable is new
    const gtsam::Values& source =
        update.new_values.exists(key) ? update.new_values : values;
    dyno::ErrorHandlingHooks::HandleILSResult handled;
    gtsam::NonlinearFactorGraph& priors = handled.pior_factors;
    switch (symbol.chr()) {
      case 'l':  // landmark (m)
        priors.addPrior<gtsam::Point3>(
            key, source.at<gtsam::Point3>(key),
            gtsam::noiseModel::Isotropic::Sigma(3u, 1.0));
        break;
      case 'x':  // keyframe pose (rad, m)
        priors.addPrior<gtsam::Pose3>(
            key, source.at<gtsam::Pose3>(key),
            gtsam::noiseModel::Diagonal::Sigmas(
                (gtsam::Vector6() << gtsam::Vector3::Constant(0.1),
                 gtsam::Vector3::Constant(1.0))
                    .finished()));
        break;
      case 'v':  // keyframe linear velocity (m/s)
        priors.addPrior<gtsam::Vector3>(
            key, source.at<gtsam::Vector3>(key),
            gtsam::noiseModel::Isotropic::Sigma(3u, 1.0));
        break;
      case 'b':  // keyframe bias, as the first keyframe's prior
        priors.addPrior<ImuError::Bias>(
            key, source.at<ImuError::Bias>(key),
            gtsam::noiseModel::Diagonal::Sigmas(
                (gtsam::Vector6() << gtsam::Vector3::Constant(0.1),
                 gtsam::Vector3::Constant(0.01))
                    .finished()));
        break;
      default:  // no prior: the update fails
        break;
    }
    return handled;
  };
  return hooks;
}

void FullGraph::optimizeImpl(
    IncrementalUpdate update,
    TrajectoryRecovery::AbsRelPoseTrajectory snapshot) {
  dyno::utils::ChronoTimingStats opt_t("full_graph.opt");
  is_running_full_opt_ = true;

  // do the work
  using SmootherInterface = dyno::IncrementalInterface<gtsam::ISAM2>;
  SmootherInterface smoother_interface(isam_.get());
  // no extra relinearisation iterations: they hit an indeterminant system on
  // parking_lot (IMU sequence, full graph without IMU factors); one iSAM2
  // update per optimisation, as plain iSAM2 does
  smoother_interface.setMaxExtraIterations(0);

  gtsam::ISAM2Result result;
  bool is_smoother_ok = smoother_interface.optimize(
      &result,
      [&](const gtsam::ISAM2&,
          SmootherInterface::UpdateArguments& update_arguments) {
        update_arguments.new_values = update.new_values;
        update_arguments.new_factors = update.new_factors;
      },
      indeterminantSystemHooks(update));

  // the weak-prior retry also failed: thrown (not fatal) so the pipeline
  // shuts down gracefully and its outputs are still written (caught where the
  // solve thread starts, in optimize)
  if (!is_smoother_ok) {
    throw std::runtime_error(
        "Full graph: iSAM2 update failed after the weak-prior retry (" +
        std::to_string(num_indeterminant_systems_) +
        " indeterminant systems so far)");
  }

  LOG(INFO) << "ISAM2 result. Error before " << result.getErrorBefore()
            << " error after " << result.getErrorAfter();

  LOG(INFO) << "New states add full graph: "
            << dyno::container_to_string(update.new_states.vo);

  // fill vio states for all new vio frames
  for (const FrameId k0 : update.new_states.vo) {
    CHECK(stateExists(k0));
    FullGraphState& fgs = this->state(k0);
    CHECK(fgs.vio_state);

    CHECK(!vio_states_.stateExists(k0));

    vio_states_.state(k0) = &fgs.vio_state.value();
    LOG(INFO) << "Adding new VO state in full graph k=" << k0;
  }

  for (const dyno::KeypointIdentifier& kpi : update.new_lmks) {
    if (kpi.objectId() == dyno::background_label) {
      vio_states_.lmks.push_back(kpi.trackletId());
    }
  }

  // update all states
  const gtsam::Values values = isam_->calculateBestEstimate();
  for (auto [k0, vio_state] : vio_states_) {
    vio_state->pose_W = values.at<gtsam::Pose3>(dyno::IdSymbol('x', k0));
    // IMU path: velocity (linear) and bias are estimated too
    const gtsam::Symbol v_sym = dyno::IdSymbol('v', k0),
                        b_sym = dyno::IdSymbol('b', k0);
    if (values.exists(v_sym)) {
      vio_state->velocity_W.linear = values.at<gtsam::Vector3>(v_sym);
      vio_state->bias = values.at<ImuError::Bias>(b_sym);
    }
  }

  // update all static lmks that are in the graph (the sync copies them)
  sync_result_ = SyncResult();
  for (const dyno::TrackletId tid : vio_states_.lmks) {
    gtsam::Point3 m_W_refined =
        values.at<gtsam::Point3>(dyno::IdSymbol('l', tid));
    // check false to indicate that this landmark is not new!
    // is, we 'assigned' not 'inserted
    CHECK(!this->setLandmark(tid, m_W_refined));
  }

  // recover the snapshot's frames for the sync (see SyncResult)
  recoverTrajectory(snapshot);

  has_update_ = true;
  is_running_full_opt_ = false;
}

}  // namespace dyno2
