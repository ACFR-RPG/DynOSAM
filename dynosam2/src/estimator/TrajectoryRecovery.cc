#include "dynosam2/estimator/TrajectoryRecovery.hpp"

#include <glog/logging.h>
#include <gtsam/base/Lie.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/slam/BetweenFactor.h>

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <iterator>
#include <vector>

#include "dynosam2/estimator/BaGraph.hpp"
#include "dynosam2/frontend/Utils.hpp"
#include "dynosam_opt/Symbols.hpp"

namespace dyno2 {

// --- TrajectoryRecovery ------------------------------------------------------

TrajectoryRecovery::Result TrajectoryRecovery::recover(
    const AbsRelPoseTrajectory& trajectory,
    const Corrections& corrections) const {
  checkInput(trajectory, corrections);

  // stage 1: poses (the method's own)
  const std::map<dyno::FrameId, gtsam::Pose3> poses =
      recoverPoses(trajectory, corrections);
  CHECK_EQ(poses.size(), trajectory.size());
  // (to within the PGO's tight prior)
  for (const auto& [frame_id, X_W_corrected] : corrections.poses) {
    CHECK(poses.at(frame_id).equals(X_W_corrected, 1e-4))
        << "Corrected frame " << frame_id << " did not keep its pose";
  }

  // stage 2: velocities, poses fixed
  Result result = finiteDifferenceVelocities(trajectory, corrections, poses);
  if (params_.velocity_method == VelocityMethod::kWnoa) {
    smoothLinearVelocities(corrections, result);
  }
  return result;
}

void TrajectoryRecovery::checkInput(const AbsRelPoseTrajectory& trajectory,
                                    const Corrections& corrections) {
  CHECK(!trajectory.empty());

  // relative poses are T_ij into their own frame j, expressed in i
  for (const auto& entry : trajectory) {
    const dyno::FrameId frame_id = entry.frame_id;
    const std::optional<RelativePose3>& relative = entry.data.relative;
    if (relative) {
      CHECK_EQ(relative->to(), frame_id)
          << "Relative pose stored at frame " << frame_id << " is into frame "
          << relative->to();
      CHECK_LT(relative->from(), frame_id);
      CHECK(relative->origin() == dyno::ReferenceFrame::LOCAL)
          << "Relative pose into frame " << frame_id
          << " must be expressed in its from() frame (LOCAL)";
    }
  }

  // the range starts at a corrected frame
  const dyno::FrameId first_frame = trajectory.minFrame();
  CHECK(corrections.poses.count(first_frame))
      << "First frame " << first_frame << " to recover is not corrected";

  // corrections only for frames in the range
  for (const auto& [frame_id, X_W] : corrections.poses) {
    CHECK(trajectory.exists(frame_id))
        << "Corrected pose for frame " << frame_id << " outside the range";
  }
  for (const auto& [frame_id, v_W] : corrections.velocities) {
    CHECK(trajectory.exists(frame_id))
        << "Corrected velocity for frame " << frame_id << " outside the range";
  }

  // timestamps strictly increase
  std::optional<dyno::Timestamp> last_timestamp;
  for (const auto& entry : trajectory) {
    if (last_timestamp) {
      CHECK_GT(entry.timestamp, *last_timestamp)
          << "Timestamps must increase (frame " << entry.frame_id << ")";
    }
    last_timestamp = entry.timestamp;
  }
}

TrajectoryRecovery::Result TrajectoryRecovery::finiteDifferenceVelocities(
    const AbsRelPoseTrajectory& trajectory, const Corrections& corrections,
    const std::map<dyno::FrameId, gtsam::Pose3>& poses) const {
  Result result;

  // the recovered pose (and timestamp) of the frame before the current one
  std::optional<std::pair<gtsam::Pose3, dyno::Timestamp>> before;

  for (const auto& entry : trajectory) {
    PoseVelocity3 state;
    state.pose = poses.at(entry.frame_id);

    // corrected velocity if given, else constant velocity from k-1 to k,
    // else (first frame, nothing before it) the current velocity
    auto corrected_it = corrections.velocities.find(entry.frame_id);
    if (corrected_it != corrections.velocities.end()) {
      state.velocity = corrected_it->second;
    } else if (before) {
      state.velocity =
          computeWorldVelocity(before->first, state.pose,
                               (entry.timestamp - before->second).seconds());
    } else {
      state.velocity = entry.data.v_W;
    }

    result.insert(entry.frame_id, entry.timestamp, state);
    before.emplace(state.pose, entry.timestamp);
  }
  return result;
}

void TrajectoryRecovery::smoothLinearVelocities(const Corrections& corrections,
                                                Result& result) const {
  // WNOA (constant-velocity) prior between consecutive frames i -> j,
  // dt = t_j - t_i, on each axis of the world-frame position p and linear
  // velocity v:
  //   r = [ p_j - p_i - v_i * dt ]      Q = Qc * [ dt^3/3  dt^2/2 ]
  //       [ v_j - v_i            ]               [ dt^2/2  dt     ]
  // With the poses fixed, r is linear in the velocities: r = c + M [v_i; v_j]
  // with c = [p_j - p_i; 0] and M = [-dt 0; -1 1]. Minimising
  // sum r^T Q^-1 r gives a block-tridiagonal normal system in the free
  // velocities; corrected velocities are known (moved to the right-hand
  // side). The axes are independent and share the same matrix, so one N x N
  // system is solved with 3 right-hand sides.
  //
  // Qc (acceleration noise density) scales every term equally and the
  // corrected velocities are exact, so the solution does not depend on it:
  // it is set to 1. It would matter once corrected velocities carry an
  // uncertainty of their own (then it becomes a parameter).
  //
  // KNOWN LIMITATION (owner-accepted, 2026-12-15): with the positions held
  // exactly, the balance between fitting the positions and keeping velocity
  // constant is fixed by the WNOA structure (about 3:1 for the positions),
  // so the smoothing is modest (about 30% less frame-to-frame velocity
  // change than the finite difference on 1 cm position noise) and cannot be
  // tuned. Only intermediate (non-corrected) frames are affected; it matters
  // only for downstream users of their velocities. If it does: estimate a
  // copy of the positions too, with the recovered positions as measurements
  // (sigma_p) and write back only the velocities; Qc / sigma_p^2 then sets
  // the smoothing and the poses still never change.
  constexpr double kQc = 1.0;

  // free velocities: every frame without a corrected velocity
  std::vector<dyno::FrameId> frame_ids;
  std::map<dyno::FrameId, int> free_index;
  for (const auto& entry : result) {
    frame_ids.push_back(entry.frame_id);
    if (!corrections.velocities.count(entry.frame_id)) {
      const int index = static_cast<int>(free_index.size());
      free_index[entry.frame_id] = index;
    }
  }
  // nothing to solve, or a single frame (no constraint): keep stage 2's
  // finite difference
  if (free_index.empty() || frame_ids.size() < 2) {
    return;
  }

  // normal equations A x = b over the free velocities
  const int num_free = static_cast<int>(free_index.size());
  std::vector<Eigen::Triplet<double>> triplets;
  Eigen::MatrixXd b = Eigen::MatrixXd::Zero(num_free, 3);

  for (size_t n = 1; n < frame_ids.size(); n++) {
    const dyno::FrameId frame_i = frame_ids[n - 1];
    const dyno::FrameId frame_j = frame_ids[n];
    const double dt =
        (result.timeAt(frame_j) - result.timeAt(frame_i)).seconds();

    // information of one axis (Q^-1)
    Eigen::Matrix2d Q;
    Q << dt * dt * dt / 3.0, dt * dt / 2.0, dt * dt / 2.0, dt;
    const Eigen::Matrix2d W = (kQc * Q).inverse();

    Eigen::Matrix2d M;
    M << -dt, 0.0, -1.0, 1.0;
    const Eigen::Matrix2d H = M.transpose() * W * M;

    // r = c + M x with c = [d; 0] on each axis; g = -M^T W c, per axis
    const gtsam::Vector3 d = result.at(frame_j).pose.translation() -
                             result.at(frame_i).pose.translation();
    const Eigen::Vector2d g_unit = -M.transpose() * W * Eigen::Vector2d(1, 0);

    // add H, g to the free rows; known (corrected) velocities go to b
    const dyno::FrameId pair[2] = {frame_i, frame_j};
    for (int p = 0; p < 2; p++) {
      auto row_it = free_index.find(pair[p]);
      if (row_it == free_index.end()) {
        continue;
      }
      const int row = row_it->second;
      b.row(row) += g_unit(p) * d.transpose();

      for (int q = 0; q < 2; q++) {
        auto col_it = free_index.find(pair[q]);
        if (col_it != free_index.end()) {
          triplets.emplace_back(row, col_it->second, H(p, q));
        } else {
          const Eigen::Vector3d& v_known =
              corrections.velocities.at(pair[q]).linear;
          b.row(row) -= H(p, q) * v_known.transpose();
        }
      }
    }
  }

  Eigen::SparseMatrix<double> A(num_free, num_free);
  A.setFromTriplets(triplets.begin(), triplets.end());
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(A);
  CHECK(solver.info() == Eigen::Success) << "WNOA velocity system is singular";
  const Eigen::MatrixXd x = solver.solve(b);

  // write back the linear part; angular stays the finite difference
  for (const auto& [frame_id, index] : free_index) {
    result.at(frame_id).velocity.linear = x.row(index).transpose();
  }
}

// --- PgoTrajectoryRecovery ---------------------------------------------------

std::map<dyno::FrameId, gtsam::Pose3> PgoTrajectoryRecovery::recoverPoses(
    const AbsRelPoseTrajectory& trajectory,
    const Corrections& corrections) const {
  const dyno::FrameId first_frame = trajectory.minFrame();
  const dyno::FrameId last_corrected = corrections.poses.rbegin()->first;

  // TODO: covariances from estimation
  const gtsam::SharedNoiseModel relative_noise_model =
      gtsam::noiseModel::Isotropic::Sigma(6u, pgo_params_.relative_sigma);
  const gtsam::SharedNoiseModel prior_noise_model =
      gtsam::noiseModel::Isotropic::Sigma(6u, pgo_params_.prior_sigma);

  // the PGO up to the last corrected frame: between factors on the relative
  // poses, priors on the corrected poses, current poses as initial values
  BaProblemInterface problem;
  for (const auto& entry : trajectory) {
    const dyno::FrameId frame_id = entry.frame_id;
    const AbsRelPose& frame = entry.data;
    if (frame_id > last_corrected) {
      break;
    }
    const gtsam::Symbol sym = dyno::IdSymbol('x', frame_id);

    if (frame_id > first_frame) {
      CHECK(frame.relative) << "No relative pose into frame " << frame_id;
      const dyno::FrameId frame_i = frame.relative->from();
      const gtsam::Pose3& T_ij = frame.relative->estimate();
      CHECK(frame_i >= first_frame)
          << "Relative pose into " << frame_id << " from " << frame_i
          << " outside the range";
      problem.addFactor(boost::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
          dyno::IdSymbol('x', frame_i), sym, T_ij, relative_noise_model));
    }

    auto corrected_it = corrections.poses.find(frame_id);
    if (corrected_it != corrections.poses.end()) {
      problem.addPrior<gtsam::Pose3>(sym, corrected_it->second,
                                     prior_noise_model);
    }
    problem.insert(sym, frame.X_W);
  }

  gtsam::Values optimised;
  const dyno::NonlinearOptimizerSummary summary =
      problem.optimize(optimised, pgo_params_.max_iterations);
  VLOG(10) << "Trajectory PGO initial error: " << summary.initial_error
           << " final error " << summary.final_error
           << " #iterations= " << summary.numIterations();

  // read back; the frames after the last corrected one are chained forward
  // with the relative poses
  std::map<dyno::FrameId, gtsam::Pose3> poses;
  for (const auto& entry : trajectory) {
    const dyno::FrameId frame_id = entry.frame_id;
    const AbsRelPose& frame = entry.data;
    if (frame_id <= last_corrected) {
      poses[frame_id] =
          optimised.at<gtsam::Pose3>(dyno::IdSymbol('x', frame_id));
      continue;
    }
    CHECK(frame.relative) << "No relative pose into frame " << frame_id;
    const dyno::FrameId frame_i = frame.relative->from();
    const gtsam::Pose3& T_ij = frame.relative->estimate();
    auto from_it = poses.find(frame_i);
    CHECK(from_it != poses.end())
        << "Relative pose into " << frame_id << " from " << frame_i
        << " outside the range";
    poses[frame_id] = from_it->second * T_ij;
  }
  return poses;
}

// --- InterpolationTrajectoryRecovery -----------------------------------------

std::map<dyno::FrameId, gtsam::Pose3>
InterpolationTrajectoryRecovery::recoverPoses(
    const AbsRelPoseTrajectory& trajectory,
    const Corrections& corrections) const {
  std::map<dyno::FrameId, gtsam::Pose3> poses;

  // rigid candidate: frame k carried along with corrected frame a
  auto candidate = [&](dyno::FrameId frame_a, const gtsam::Pose3& X_W_k) {
    const gtsam::Pose3& X_W_a = trajectory.at(frame_a).X_W;
    const gtsam::Pose3& X_W_a_corrected = corrections.poses.at(frame_a);
    return X_W_a_corrected * (X_W_a.inverse() * X_W_k);
  };

  // one pass in frame order, tracking the corrected frames on either side
  auto next_corrected = corrections.poses.begin();
  std::optional<dyno::FrameId> prev_corrected;

  for (const auto& entry : trajectory) {
    const dyno::FrameId frame_id = entry.frame_id;
    const AbsRelPose& frame = entry.data;
    // move the corrected neighbours along
    while (next_corrected != corrections.poses.end() &&
           next_corrected->first < frame_id) {
      prev_corrected = next_corrected->first;
      ++next_corrected;
    }

    // corrected frame: its corrected pose
    if (next_corrected != corrections.poses.end() &&
        next_corrected->first == frame_id) {
      poses[frame_id] = next_corrected->second;
      continue;
    }

    // checkInput guarantees a corrected frame before every other frame
    CHECK(prev_corrected);
    const dyno::FrameId frame_a = *prev_corrected;
    const gtsam::Pose3 A = candidate(frame_a, frame.X_W);

    // after the last corrected frame: rigid with it
    if (next_corrected == corrections.poses.end()) {
      poses[frame_id] = A;
      continue;
    }

    // between a and b: blend the two candidates by time
    const dyno::FrameId frame_b = next_corrected->first;
    const gtsam::Pose3 B = candidate(frame_b, frame.X_W);
    const dyno::Timestamp t_a = trajectory.timeAt(frame_a);
    const dyno::Timestamp t_b = trajectory.timeAt(frame_b);
    const double s = (entry.timestamp - t_a) / (t_b - t_a);  // in [0, 1]

    // rotation and translation separately (SLERP, lerp): not Pose3's own
    // interpolation, which follows the SE(3) geodesic and couples the two
    const gtsam::Rot3 R = A.rotation().slerp(s, B.rotation());
    const gtsam::Point3 p =
        gtsam::interpolate<gtsam::Point3>(A.translation(), B.translation(), s);
    poses[frame_id] = gtsam::Pose3(R, p);
  }
  return poses;
}

}  // namespace dyno2
