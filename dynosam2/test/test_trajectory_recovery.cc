#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <gtsam/base/TestableAssertions.h>

#include <cmath>
#include <random>

#include "dynosam2/estimator/TrajectoryRecovery.hpp"

using namespace dyno2;
using AbsRelPose = TrajectoryRecovery::AbsRelPose;
using AbsRelPoseTrajectory = TrajectoryRecovery::AbsRelPoseTrajectory;
using Corrections = TrajectoryRecovery::Corrections;
using VelocityMethod = TrajectoryRecovery::VelocityMethod;

namespace {

constexpr double kDt = 0.1;
const gtsam::Vector3 kLinearVelocity(1.0, 0.2, -0.5);
constexpr double kYawRate = 0.3;  // rad/s, about the camera y axis

// pose at time t of a constant-velocity trajectory that also turns
gtsam::Pose3 trajectoryPose(double t) {
  return gtsam::Pose3(gtsam::Rot3::Ry(kYawRate * t),
                      gtsam::Point3(kLinearVelocity * t));
}

// frames first..last of the trajectory as current poses, every frame with the
// relative pose from the frame before
AbsRelPoseTrajectory makeTrajectory(dyno::FrameId first, dyno::FrameId last) {
  AbsRelPoseTrajectory trajectory;
  for (dyno::FrameId k = first; k <= last; k++) {
    const double timestamp = k * kDt;
    AbsRelPose frame;
    frame.X_W = trajectoryPose(timestamp);
    frame.v_W.linear = kLinearVelocity;
    if (k > 0) {
      // T_ij = X_i^-1 X_j, expressed in i
      frame.relative.emplace(trajectoryPose((k - 1) * kDt).between(frame.X_W),
                             dyno::ReferenceFrame::LOCAL, k - 1, k);
    }
    trajectory.insert(k, timestamp, frame);
  }
  return trajectory;
}

// frames 0..2 on a straight line along x (no rotation), at the given times
AbsRelPoseTrajectory makeStraightTrajectory(const double (&timestamps)[3]) {
  AbsRelPoseTrajectory trajectory;
  for (dyno::FrameId k = 0; k <= 2; k++) {
    AbsRelPose frame;
    frame.X_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(k, 0, 0));
    trajectory.insert(k, timestamps[k], frame);
  }
  return trajectory;
}

// corrects the given frames by the same left (world) transform C
void correctRigidly(const AbsRelPoseTrajectory& trajectory,
                    Corrections& corrections, const gtsam::Pose3& C,
                    const std::vector<dyno::FrameId>& frame_ids) {
  for (const dyno::FrameId k : frame_ids) {
    corrections.poses[k] = C * trajectory.at(k).X_W;
  }
}

const gtsam::Pose3 kCorrection(gtsam::Rot3::RzRyRx(0.02, -0.05, 0.03),
                               gtsam::Point3(0.3, -0.1, 0.2));

}  // namespace

// --- interpolation: poses ----------------------------------------------------

TEST(InterpolationTrajectoryRecovery, CorrectedFramesKeepTheirPose) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 6);
  Corrections corrections;
  correctRigidly(trajectory, corrections, kCorrection, {0, 3});
  correctRigidly(trajectory, corrections, kCorrection.inverse(), {6});

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  for (const auto& [k, X_W_corrected] : corrections.poses) {
    EXPECT_TRUE(result.at(k).pose.equals(X_W_corrected, 1e-9)) << k;
  }
}

TEST(InterpolationTrajectoryRecovery, EqualCorrectionsMoveEveryFrameRigidly) {
  // with one correction everywhere both candidates are C * X_k
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 8);
  Corrections corrections;
  correctRigidly(trajectory, corrections, kCorrection, {0, 4, 8});

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  for (const auto& entry : trajectory) {
    const dyno::FrameId k = entry.frame_id;
    const AbsRelPose& frame = entry.data;
    EXPECT_TRUE(result.at(k).pose.equals(kCorrection * frame.X_W, 1e-9)) << k;
  }
}

TEST(InterpolationTrajectoryRecovery, BlendsHalfwayAtTheMidpoint) {
  // straight trajectory, no rotation; b's correction is a yaw of theta about
  // b and a lift in y. Halfway: half the rotation, half the lift
  const AbsRelPoseTrajectory trajectory =
      makeStraightTrajectory({0.0, kDt, 2 * kDt});
  Corrections corrections;
  const double theta = 0.2;
  corrections.poses[0] = trajectory.at(0).X_W;
  corrections.poses[2] =
      gtsam::Pose3(gtsam::Rot3::Ry(theta), gtsam::Point3(2, 1, 0));

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  const gtsam::Pose3& X_1 = result.at(1).pose;

  // A = X_1 (a not moved); B = X'_2 * (X_2^-1 X_1): one unit behind frame 2
  // along its rotated x axis
  const gtsam::Point3 p_B =
      gtsam::Point3(2, 1, 0) +
      gtsam::Rot3::Ry(theta).rotate(gtsam::Point3(-1, 0, 0));
  const gtsam::Point3 expected_p = 0.5 * (gtsam::Point3(1, 0, 0) + p_B);

  EXPECT_TRUE(X_1.rotation().equals(gtsam::Rot3::Ry(theta / 2), 1e-9));
  EXPECT_TRUE(gtsam::assert_equal(expected_p, X_1.translation(), 1e-9));
}

TEST(InterpolationTrajectoryRecovery, BlendWeightFollowsTimeNotFrameCount) {
  // frame 1 is at 90% of the time from a to b: it takes 90% of b's change
  const AbsRelPoseTrajectory trajectory =
      makeStraightTrajectory({0.0, 0.9, 1.0});
  Corrections corrections;
  corrections.poses[0] = trajectory.at(0).X_W;
  corrections.poses[2] =
      gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(2, 1, 0));  // lift only

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  EXPECT_NEAR(result.at(1).pose.translation().y(), 0.9, 1e-9);
}

TEST(InterpolationTrajectoryRecovery, FramesAfterLastCorrectedMoveRigidly) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 6);
  Corrections corrections;
  corrections.poses[0] = trajectory.at(0).X_W;
  correctRigidly(trajectory, corrections, kCorrection, {3});

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  const gtsam::Pose3 C =
      corrections.poses.at(3) * trajectory.at(3).X_W.inverse();
  for (dyno::FrameId k = 4; k <= 6; k++) {
    EXPECT_TRUE(result.at(k).pose.equals(C * trajectory.at(k).X_W, 1e-9)) << k;
  }
}

TEST(InterpolationTrajectoryRecovery, DoesNotDependOnTheWorldOrigin) {
  // moving the whole problem by G (current and corrected) moves the result
  // by G
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 6);
  Corrections corrections;
  corrections.poses[0] = trajectory.at(0).X_W;
  correctRigidly(trajectory, corrections, kCorrection, {3});
  correctRigidly(trajectory, corrections, kCorrection.inverse(), {6});

  const gtsam::Pose3 G(gtsam::Rot3::RzRyRx(0.5, -1.0, 2.0),
                       gtsam::Point3(100, -50, 20));
  AbsRelPoseTrajectory moved = trajectory;
  for (auto& entry : moved) entry.data.X_W = G * entry.data.X_W;
  Corrections moved_corrections = corrections;
  for (auto& [k, X_W] : moved_corrections.poses) X_W = G * X_W;

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  const auto result_moved =
      InterpolationTrajectoryRecovery().recover(moved, moved_corrections);
  for (const auto& entry : result) {
    const dyno::FrameId k = entry.frame_id;
    const PoseVelocity3& state = entry.data;
    EXPECT_TRUE(result_moved.at(k).pose.equals(G * state.pose, 1e-6)) << k;
  }
}

TEST(InterpolationTrajectoryRecovery, ContinuousAtCorrectedFrames) {
  // a frame just after a corrected frame barely differs from its candidate
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 1000);
  Corrections corrections;
  corrections.poses[0] = trajectory.at(0).X_W;
  correctRigidly(trajectory, corrections, kCorrection, {1000});

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  const gtsam::Pose3 A = trajectory.at(1).X_W;  // a = 0 is not moved
  const gtsam::Pose3 delta = A.between(result.at(1).pose);
  EXPECT_LT(delta.translation().norm(), 1e-2);
  EXPECT_LT(gtsam::Rot3::Logmap(delta.rotation()).norm(), 1e-3);
}

// --- PGO: poses --------------------------------------------------------------

TEST(PgoTrajectoryRecovery, ConsistentInputIsUnchanged) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 6);
  Corrections corrections;
  for (const dyno::FrameId k : {0, 3, 6}) {
    corrections.poses[k] = trajectory.at(k).X_W;
  }

  const auto result = PgoTrajectoryRecovery().recover(trajectory, corrections);
  for (const auto& entry : trajectory) {
    const dyno::FrameId k = entry.frame_id;
    const AbsRelPose& frame = entry.data;
    EXPECT_TRUE(result.at(k).pose.equals(frame.X_W, 1e-6)) << k;
  }
}

TEST(PgoTrajectoryRecovery, EqualCorrectionsMoveEveryFrameRigidly) {
  // C * X_k satisfies every between factor and every prior
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 6);
  Corrections corrections;
  correctRigidly(trajectory, corrections, kCorrection, {0, 3, 6});

  PgoTrajectoryRecovery::PgoParams pgo_params;
  pgo_params.max_iterations = 10;
  const auto result =
      PgoTrajectoryRecovery(pgo_params).recover(trajectory, corrections);
  for (const auto& entry : trajectory) {
    const dyno::FrameId k = entry.frame_id;
    const AbsRelPose& frame = entry.data;
    EXPECT_TRUE(result.at(k).pose.equals(kCorrection * frame.X_W, 1e-4)) << k;
  }
}

TEST(PgoTrajectoryRecovery, FramesAfterLastCorrectedAreChained) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 6);
  Corrections corrections;
  corrections.poses[0] = trajectory.at(0).X_W;
  correctRigidly(trajectory, corrections, kCorrection, {3});

  const auto result = PgoTrajectoryRecovery().recover(trajectory, corrections);
  for (dyno::FrameId k = 4; k <= 6; k++) {
    const RelativePose3& relative = *trajectory.at(k).relative;
    EXPECT_TRUE(result.at(k).pose.equals(
        result.at(relative.from()).pose * relative.estimate(), 1e-9))
        << k;
  }
}

TEST(PgoTrajectoryRecovery, SpreadsAConflictBetweenCorrectedFrames) {
  // corrections disagree: the frames in between end up between them
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 4);
  Corrections corrections;
  corrections.poses[0] = trajectory.at(0).X_W;
  corrections.poses[4] = gtsam::Pose3(
      trajectory.at(4).X_W.rotation(),
      trajectory.at(4).X_W.translation() + gtsam::Point3(0, 0.4, 0));

  PgoTrajectoryRecovery::PgoParams pgo_params;
  pgo_params.max_iterations = 10;
  const auto result =
      PgoTrajectoryRecovery(pgo_params).recover(trajectory, corrections);
  double last_lift = 0.0;
  for (dyno::FrameId k = 1; k <= 3; k++) {
    const double lift = result.at(k).pose.translation().y() -
                        trajectory.at(k).X_W.translation().y();
    EXPECT_GT(lift, last_lift) << k;
    EXPECT_LT(lift, 0.4) << k;
    last_lift = lift;
  }
}

// --- velocities --------------------------------------------------------------

TEST(TrajectoryRecoveryVelocity, FiniteDifferenceUsesTheFrameBefore) {
  // every frame after the first (which keeps its own velocity)
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 5);
  Corrections corrections;
  correctRigidly(trajectory, corrections, gtsam::Pose3(), {0, 5});

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  for (const auto& entry : result) {
    const dyno::FrameId k = entry.frame_id;
    const PoseVelocity3& state = entry.data;
    if (k == 0) continue;
    EXPECT_TRUE(
        gtsam::assert_equal(kLinearVelocity, state.velocity.linear, 1e-9))
        << k;
    // angular velocity about y, in the world frame
    EXPECT_TRUE(gtsam::assert_equal(gtsam::Vector3(0, kYawRate, 0),
                                    state.velocity.angular, 1e-9))
        << k;
  }
}

TEST(TrajectoryRecoveryVelocity, FirstFrameKeepsItsVelocity) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 3);
  Corrections corrections;
  trajectory.at(0).v_W.linear = gtsam::Vector3(9, 9, 9);
  correctRigidly(trajectory, corrections, gtsam::Pose3(), {0, 3});

  const auto result =
      InterpolationTrajectoryRecovery().recover(trajectory, corrections);
  EXPECT_TRUE(gtsam::assert_equal(gtsam::Vector3(9, 9, 9),
                                  result.at(0).velocity.linear));
}

TEST(TrajectoryRecoveryVelocity, CorrectedVelocitiesAreKept) {
  for (const VelocityMethod method :
       {VelocityMethod::kFiniteDifference, VelocityMethod::kWnoa}) {
    AbsRelPoseTrajectory trajectory = makeTrajectory(0, 6);
    Corrections corrections;
    correctRigidly(trajectory, corrections, gtsam::Pose3(), {0, 3, 6});
    Velocity3 v;
    v.linear = gtsam::Vector3(0.5, 0.5, 0.5);
    v.angular = gtsam::Vector3(0.1, 0, 0);
    corrections.velocities[3] = v;

    TrajectoryRecovery::Params params;
    params.velocity_method = method;
    const auto result = InterpolationTrajectoryRecovery(params).recover(
        trajectory, corrections);
    EXPECT_TRUE(gtsam::assert_equal(v.linear, result.at(3).velocity.linear));
    EXPECT_TRUE(gtsam::assert_equal(v.angular, result.at(3).velocity.angular));
  }
}

TEST(TrajectoryRecoveryVelocity, WnoaIsExactOnConstantVelocity) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 10);
  Corrections corrections;
  correctRigidly(trajectory, corrections, gtsam::Pose3(), {0, 5, 10});

  TrajectoryRecovery::Params params;
  params.velocity_method = VelocityMethod::kWnoa;
  const auto result =
      InterpolationTrajectoryRecovery(params).recover(trajectory, corrections);
  for (const auto& entry : result) {
    const dyno::FrameId k = entry.frame_id;
    const PoseVelocity3& state = entry.data;
    EXPECT_TRUE(
        gtsam::assert_equal(kLinearVelocity, state.velocity.linear, 1e-6))
        << k;
  }
}

TEST(TrajectoryRecoveryVelocity, WnoaDoesNotChangePoses) {
  // the two-stage design: the velocity method never moves the poses
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 10);
  Corrections corrections;
  corrections.poses[0] = trajectory.at(0).X_W;
  correctRigidly(trajectory, corrections, kCorrection, {5, 10});

  TrajectoryRecovery::Params wnoa;
  wnoa.velocity_method = VelocityMethod::kWnoa;
  const auto with_fd = PgoTrajectoryRecovery().recover(trajectory, corrections);
  const auto with_wnoa =
      PgoTrajectoryRecovery(PgoTrajectoryRecovery::PgoParams(), wnoa)
          .recover(trajectory, corrections);
  for (const auto& entry : with_fd) {
    const dyno::FrameId k = entry.frame_id;
    const PoseVelocity3& state = entry.data;
    EXPECT_TRUE(state.pose.equals(with_wnoa.at(k).pose, 1e-12)) << k;
  }
}

TEST(TrajectoryRecoveryVelocity, WnoaIsSmootherThanFiniteDifference) {
  // noisy positions: frame-to-frame velocity changes are smaller with WNOA
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 50);
  Corrections corrections;
  std::mt19937 rng(7);
  std::normal_distribution<double> noise(0.0, 0.01);
  for (auto& entry : trajectory) {
    if (entry.frame_id == 0) continue;
    AbsRelPose& frame = entry.data;
    frame.X_W =
        gtsam::Pose3(frame.X_W.rotation(),
                     frame.X_W.translation() +
                         gtsam::Point3(noise(rng), noise(rng), noise(rng)));
  }
  correctRigidly(trajectory, corrections, gtsam::Pose3(), {0, 50});

  auto roughness = [](const TrajectoryRecovery::Result& result) {
    double sum = 0.0;
    const PoseVelocity3* last = nullptr;
    for (const auto& entry : result) {
      const dyno::FrameId k = entry.frame_id;
      const PoseVelocity3& state = entry.data;
      if (last) sum += (state.velocity.linear - last->velocity.linear).norm();
      last = &state;
    }
    return sum;
  };

  TrajectoryRecovery::Params wnoa;
  wnoa.velocity_method = VelocityMethod::kWnoa;
  const double fd_roughness = roughness(
      InterpolationTrajectoryRecovery().recover(trajectory, corrections));
  const double wnoa_roughness = roughness(
      InterpolationTrajectoryRecovery(wnoa).recover(trajectory, corrections));
  // with the poses held exactly the smoothing is modest (about 30% here) and
  // fixed by the WNOA structure; see the note in smoothLinearVelocities
  EXPECT_LT(wnoa_roughness, fd_roughness)
      << "fd " << fd_roughness << " wnoa " << wnoa_roughness;
}

// --- checks on the inputs
// ------------------------------------------------------------

TEST(TrajectoryRecoveryDeathTest, FirstFrameMustBeCorrected) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 3);
  Corrections corrections;
  correctRigidly(trajectory, corrections, gtsam::Pose3(), {2});
  EXPECT_DEATH(
      InterpolationTrajectoryRecovery().recover(trajectory, corrections),
      "is not corrected");
}

TEST(TrajectoryRecoveryDeathTest, RelativePoseMustBeLocalAndIntoItsFrame) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 3);
  Corrections corrections;
  correctRigidly(trajectory, corrections, gtsam::Pose3(), {0, 3});

  AbsRelPoseTrajectory wrong_frame = trajectory;
  wrong_frame.at(2).relative.emplace(gtsam::Pose3(),
                                     dyno::ReferenceFrame::GLOBAL, 1, 2);
  EXPECT_DEATH(
      InterpolationTrajectoryRecovery().recover(wrong_frame, corrections),
      "LOCAL");

  AbsRelPoseTrajectory wrong_to = trajectory;
  wrong_to.at(2).relative.emplace(gtsam::Pose3(), dyno::ReferenceFrame::LOCAL,
                                  1, 3);
  EXPECT_DEATH(InterpolationTrajectoryRecovery().recover(wrong_to, corrections),
               "is into frame");
}

TEST(TrajectoryRecoveryDeathTest, TimestampsMustIncrease) {
  AbsRelPoseTrajectory trajectory = makeTrajectory(0, 3);
  Corrections corrections;
  trajectory.get(2).timestamp = trajectory.timeAt(1);
  correctRigidly(trajectory, corrections, gtsam::Pose3(), {0, 3});
  EXPECT_DEATH(
      InterpolationTrajectoryRecovery().recover(trajectory, corrections),
      "Timestamps must increase");
}
