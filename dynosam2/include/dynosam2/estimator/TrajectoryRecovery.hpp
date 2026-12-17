#pragma once

#include <gtsam/geometry/Pose3.h>

#include <map>
#include <memory>
#include <optional>

#include "dynosam2/common/Types.hpp"
#include "dynosam_common/Trajectories.hpp"
#include "dynosam_common/Types.hpp"

namespace dyno2 {

//! A relative pose in the heavy indexed notation: estimate T_ij, from() = i,
//! to() = j, reference frame LOCAL (expressed in i)
using RelativePose3 = dyno::HeavyReferenceFrameValue<gtsam::Pose3>;

/**
 * @brief Recovers the poses and velocities of a run of frames once some of
 * them have been corrected: by the VIO window BA (VioGraph::optimize, which
 * corrects the window frames and must carry the regular frames in between
 * along) or by the full graph (FullGraph::recoverTrajectory, which corrects
 * keyframes and must carry every other frame along).
 *
 * Two stages:
 *  1. Poses (recoverPoses, one implementation per method: PGO or
 *     interpolation). Velocities play no part here.
 *  2. Velocities, with the poses from stage 1 held fixed (shared, in this
 *     class): a corrected velocity is kept; any other frame gets either the
 *     constant-velocity finite difference of the recovered poses, or a
 *     white-noise-on-acceleration (WNOA) smoothing solve.
 *
 * Why two stages: the poses are what the system is evaluated on and they must
 * drive it; the velocities should only be smooth and consistent with them.
 * Smoothing velocities jointly with the poses (one WNOA prior in the pose
 * problem) would also pull the poses towards constant velocity, so the
 * velocity stage only ever reads the recovered poses and never changes them.
 * With the poses fixed the velocity problem is also linear (one small sparse
 * solve, no iterations).
 *
 * Inputs: the trajectory to recover (AbsRelPoseTrajectory: each frame's
 * current estimate and its frontend relative pose, in order, timestamps
 * strictly increasing) and the corrections (Corrections: corrected poses and
 * optionally velocities for some of its frames). The first frame must be
 * corrected: no caller recovers frames before the oldest corrected one.
 */
class TrajectoryRecovery {
 public:
  using Ptr = std::shared_ptr<TrajectoryRecovery>;

  enum class VelocityMethod {
    //! v_k from the recovered poses of k-1 and k (computeWorldVelocity)
    kFiniteDifference,
    //! linear velocity by WNOA smoothing (angular: finite difference).
    //! Smoothing strength is fixed and modest: see smoothLinearVelocities
    kWnoa
  };

  struct Params {
    VelocityMethod velocity_method = VelocityMethod::kFiniteDifference;
  };

  //! A frame's absolute pose (its current estimate, before the corrections)
  //! and its relative pose (how the frontend measured it from an earlier
  //! frame)
  struct AbsRelPose {
    //! current pose
    gtsam::Pose3 X_W;
    //! current velocity (world frame)
    Velocity3 v_W;
    //! frontend relative pose into this frame j: T_ij = X_W_i^-1 * X_W_j,
    //! the pose of j expressed in i (RelativePoseError::deltaXij), with
    //! from() = i, to() = j and reference frame LOCAL. i is usually j - 1.
    //! Used by PGO; unset for a frame with none (e.g. the first frame of the
    //! system)
    std::optional<RelativePose3> relative;
  };

  //! Every frame to recover, in order (with its timestamp)
  using AbsRelPoseTrajectory = dyno::Trajectory<AbsRelPose>;

  //! Corrected states for some frames of the trajectory (at least the first)
  struct Corrections {
    std::map<dyno::FrameId, gtsam::Pose3> poses;
    //! optional (e.g. the BA's on the IMU path); kept as given
    std::map<dyno::FrameId, Velocity3> velocities;
  };

  //! Recovered pose and velocity of every frame of the trajectory
  using Result = dyno::Trajectory<PoseVelocity3>;

  TrajectoryRecovery() = default;
  explicit TrajectoryRecovery(const Params& params) : params_(params) {}
  virtual ~TrajectoryRecovery() = default;

  /// Recovered pose and velocity for every frame of trajectory. A frame
  /// without a corrected velocity gets the finite difference from the frame
  /// before it; the first frame (nothing before it) keeps its own
  Result recover(const AbsRelPoseTrajectory& trajectory,
                 const Corrections& corrections) const;

  const Params& params() const { return params_; }

 protected:
  /// Stage 1: recovered pose for every frame of trajectory. Corrected
  /// frames must come out at their corrected pose (PGO: to within its prior)
  virtual std::map<dyno::FrameId, gtsam::Pose3> recoverPoses(
      const AbsRelPoseTrajectory& trajectory,
      const Corrections& corrections) const = 0;

 private:
  /// Checks the assumptions listed in the class comment
  static void checkInput(const AbsRelPoseTrajectory& trajectory,
                         const Corrections& corrections);

  /// Stage 2, finite difference (angular velocity in both methods)
  Result finiteDifferenceVelocities(
      const AbsRelPoseTrajectory& trajectory, const Corrections& corrections,
      const std::map<dyno::FrameId, gtsam::Pose3>& poses) const;

  /// Stage 2, WNOA: replaces the linear velocity of every frame without a
  /// corrected velocity
  void smoothLinearVelocities(const Corrections& corrections,
                              Result& result) const;

  Params params_;
};

/**
 * @brief Pose recovery by pose-graph optimisation (what both graphs did
 * before TrajectoryRecovery): between factors on the frontend relative poses
 * and tight priors on the corrected poses, up to the last corrected frame;
 * frames after it are chained forward from it with the relative poses.
 */
class PgoTrajectoryRecovery : public TrajectoryRecovery {
 public:
  struct PgoParams {
    int max_iterations = 3;
    //! sigma of the between factors (isotropic, 6-dof)
    double relative_sigma = 0.8;
    //! sigma of the priors on corrected poses (isotropic, 6-dof)
    double prior_sigma = 0.00001;
  };

  PgoTrajectoryRecovery() = default;
  explicit PgoTrajectoryRecovery(const PgoParams& pgo_params)
      : pgo_params_(pgo_params) {}
  PgoTrajectoryRecovery(const PgoParams& pgo_params, const Params& params)
      : TrajectoryRecovery(params), pgo_params_(pgo_params) {}

 protected:
  std::map<dyno::FrameId, gtsam::Pose3> recoverPoses(
      const AbsRelPoseTrajectory& trajectory,
      const Corrections& corrections) const override;

 private:
  PgoParams pgo_params_;
};

/**
 * @brief Pose recovery by interpolation (no solve).
 *
 *  - A corrected frame a keeps its corrected pose X'_a.
 *  - A frame k between consecutive corrected frames a < k < b blends two
 *    rigid candidates, each carrying k along with one neighbour's correction:
 *      A = X'_a * (X_a^-1 * X_k),   B = X'_b * (X_b^-1 * X_k)
 *    with s = (t_k - t_a) / (t_b - t_a):
 *      R'_k = R_A * Exp(s * Log(R_A^T * R_B))     (SLERP)
 *      p'_k = (1 - s) * p_A + s * p_B             (lerp)
 *  - A frame k after the last corrected frame n moves rigidly with n:
 *      X'_k = X'_n * X_n^-1 * X_k
 *
 * The candidates use relative poses, so the result does not depend on where
 * the world origin is, and with equal corrections every frame moves by the
 * same rigid transform.
 */
class InterpolationTrajectoryRecovery : public TrajectoryRecovery {
 public:
  using TrajectoryRecovery::TrajectoryRecovery;

 protected:
  std::map<dyno::FrameId, gtsam::Pose3> recoverPoses(
      const AbsRelPoseTrajectory& trajectory,
      const Corrections& corrections) const override;
};

}  // namespace dyno2
