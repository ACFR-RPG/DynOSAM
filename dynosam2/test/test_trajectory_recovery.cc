#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <gtsam/base/TestableAssertions.h>

#include <cmath>
#include <random>

#include "dynosam2/estimator/TrajectoryRecovery.hpp"

using namespace dyno2;
using Input = TrajectoryRecovery::Input;
using Frame = TrajectoryRecovery::Frame;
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
Input makeInput(dyno::FrameId first, dyno::FrameId last) {
  Input input;
  for (dyno::FrameId k = first; k <= last; k++) {
    Frame frame;
    frame.timestamp = k * kDt;
    frame.X_W = trajectoryPose(frame.timestamp);
    frame.v_W.linear = kLinearVelocity;
    if (k > 0) {
      // T_ij = X_i^-1 X_j, expressed in i
      frame.relative.emplace(trajectoryPose((k - 1) * kDt).between(frame.X_W),
                             dyno::ReferenceFrame::LOCAL, k - 1, k);
    }
    input.frames[k] = frame;
  }
  return input;
}

// corrects the given frames by the same left (world) transform C
void correctRigidly(Input& input, const gtsam::Pose3& C,
                    const std::vector<dyno::FrameId>& frame_ids) {
  for (const dyno::FrameId k : frame_ids) {
    input.corrected_poses[k] = C * input.frames.at(k).X_W;
  }
}

const gtsam::Pose3 kCorrection(gtsam::Rot3::RzRyRx(0.02, -0.05, 0.03),
                               gtsam::Point3(0.3, -0.1, 0.2));

}  // namespace

// --- interpolation: poses ----------------------------------------------------

TEST(InterpolationTrajectoryRecovery, CorrectedFramesKeepTheirPose) {
  Input input = makeInput(0, 6);
  correctRigidly(input, kCorrection, {0, 3});
  correctRigidly(input, kCorrection.inverse(), {6});

  const auto result = InterpolationTrajectoryRecovery().recover(input);
  for (const auto& [k, X_W_corrected] : input.corrected_poses) {
    EXPECT_TRUE(result.at(k).pose.equals(X_W_corrected, 1e-9)) << k;
  }
}

TEST(InterpolationTrajectoryRecovery, EqualCorrectionsMoveEveryFrameRigidly) {
  // with one correction everywhere both candidates are C * X_k
  Input input = makeInput(0, 8);
  correctRigidly(input, kCorrection, {0, 4, 8});

  const auto result = InterpolationTrajectoryRecovery().recover(input);
  for (const auto& [k, frame] : input.frames) {
    EXPECT_TRUE(result.at(k).pose.equals(kCorrection * frame.X_W, 1e-9)) << k;
  }
}

TEST(InterpolationTrajectoryRecovery, BlendsHalfwayAtTheMidpoint) {
  // straight trajectory, no rotation; b's correction is a yaw of theta about
  // b and a lift in y. Halfway: half the rotation, half the lift
  Input input;
  for (dyno::FrameId k = 0; k <= 2; k++) {
    Frame frame;
    frame.timestamp = k * kDt;
    frame.X_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(k, 0, 0));
    input.frames[k] = frame;
  }
  const double theta = 0.2;
  input.corrected_poses[0] = input.frames.at(0).X_W;
  input.corrected_poses[2] =
      gtsam::Pose3(gtsam::Rot3::Ry(theta), gtsam::Point3(2, 1, 0));

  const auto result = InterpolationTrajectoryRecovery().recover(input);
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
  Input input;
  const double timestamps[3] = {0.0, 0.9, 1.0};
  for (dyno::FrameId k = 0; k <= 2; k++) {
    Frame frame;
    frame.timestamp = timestamps[k];
    frame.X_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(k, 0, 0));
    input.frames[k] = frame;
  }
  input.corrected_poses[0] = input.frames.at(0).X_W;
  input.corrected_poses[2] =
      gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(2, 1, 0));  // lift only

  const auto result = InterpolationTrajectoryRecovery().recover(input);
  EXPECT_NEAR(result.at(1).pose.translation().y(), 0.9, 1e-9);
}

TEST(InterpolationTrajectoryRecovery, FramesAfterLastCorrectedMoveRigidly) {
  Input input = makeInput(0, 6);
  input.corrected_poses[0] = input.frames.at(0).X_W;
  correctRigidly(input, kCorrection, {3});

  const auto result = InterpolationTrajectoryRecovery().recover(input);
  const gtsam::Pose3 C =
      input.corrected_poses.at(3) * input.frames.at(3).X_W.inverse();
  for (dyno::FrameId k = 4; k <= 6; k++) {
    EXPECT_TRUE(result.at(k).pose.equals(C * input.frames.at(k).X_W, 1e-9))
        << k;
  }
}

TEST(InterpolationTrajectoryRecovery, DoesNotDependOnTheWorldOrigin) {
  // moving the whole problem by G (current and corrected) moves the result
  // by G
  Input input = makeInput(0, 6);
  input.corrected_poses[0] = input.frames.at(0).X_W;
  correctRigidly(input, kCorrection, {3});
  correctRigidly(input, kCorrection.inverse(), {6});

  const gtsam::Pose3 G(gtsam::Rot3::RzRyRx(0.5, -1.0, 2.0),
                       gtsam::Point3(100, -50, 20));
  Input moved = input;
  for (auto& [k, frame] : moved.frames) frame.X_W = G * frame.X_W;
  for (auto& [k, X_W] : moved.corrected_poses) X_W = G * X_W;

  const auto result = InterpolationTrajectoryRecovery().recover(input);
  const auto result_moved = InterpolationTrajectoryRecovery().recover(moved);
  for (const auto& [k, state] : result) {
    EXPECT_TRUE(result_moved.at(k).pose.equals(G * state.pose, 1e-6)) << k;
  }
}

TEST(InterpolationTrajectoryRecovery, ContinuousAtCorrectedFrames) {
  // a frame just after a corrected frame barely differs from its candidate
  Input input = makeInput(0, 1000);
  input.corrected_poses[0] = input.frames.at(0).X_W;
  correctRigidly(input, kCorrection, {1000});

  const auto result = InterpolationTrajectoryRecovery().recover(input);
  const gtsam::Pose3 A = input.frames.at(1).X_W;  // a = 0 is not moved
  const gtsam::Pose3 delta = A.between(result.at(1).pose);
  EXPECT_LT(delta.translation().norm(), 1e-2);
  EXPECT_LT(gtsam::Rot3::Logmap(delta.rotation()).norm(), 1e-3);
}

// --- PGO: poses --------------------------------------------------------------

TEST(PgoTrajectoryRecovery, ConsistentInputIsUnchanged) {
  Input input = makeInput(0, 6);
  for (const dyno::FrameId k : {0, 3, 6}) {
    input.corrected_poses[k] = input.frames.at(k).X_W;
  }

  const auto result = PgoTrajectoryRecovery().recover(input);
  for (const auto& [k, frame] : input.frames) {
    EXPECT_TRUE(result.at(k).pose.equals(frame.X_W, 1e-6)) << k;
  }
}

TEST(PgoTrajectoryRecovery, EqualCorrectionsMoveEveryFrameRigidly) {
  // C * X_k satisfies every between factor and every prior
  Input input = makeInput(0, 6);
  correctRigidly(input, kCorrection, {0, 3, 6});

  PgoTrajectoryRecovery::PgoParams pgo_params;
  pgo_params.max_iterations = 10;
  const auto result = PgoTrajectoryRecovery(pgo_params).recover(input);
  for (const auto& [k, frame] : input.frames) {
    EXPECT_TRUE(result.at(k).pose.equals(kCorrection * frame.X_W, 1e-4)) << k;
  }
}

TEST(PgoTrajectoryRecovery, FramesAfterLastCorrectedAreChained) {
  Input input = makeInput(0, 6);
  input.corrected_poses[0] = input.frames.at(0).X_W;
  correctRigidly(input, kCorrection, {3});

  const auto result = PgoTrajectoryRecovery().recover(input);
  for (dyno::FrameId k = 4; k <= 6; k++) {
    const RelativePose3& relative = *input.frames.at(k).relative;
    EXPECT_TRUE(result.at(k).pose.equals(
        result.at(relative.from()).pose * relative.estimate(), 1e-9))
        << k;
  }
}

TEST(PgoTrajectoryRecovery, SpreadsAConflictBetweenCorrectedFrames) {
  // corrections disagree: the frames in between end up between them
  Input input = makeInput(0, 4);
  input.corrected_poses[0] = input.frames.at(0).X_W;
  input.corrected_poses[4] = gtsam::Pose3(
      input.frames.at(4).X_W.rotation(),
      input.frames.at(4).X_W.translation() + gtsam::Point3(0, 0.4, 0));

  PgoTrajectoryRecovery::PgoParams pgo_params;
  pgo_params.max_iterations = 10;
  const auto result = PgoTrajectoryRecovery(pgo_params).recover(input);
  double last_lift = 0.0;
  for (dyno::FrameId k = 1; k <= 3; k++) {
    const double lift = result.at(k).pose.translation().y() -
                        input.frames.at(k).X_W.translation().y();
    EXPECT_GT(lift, last_lift) << k;
    EXPECT_LT(lift, 0.4) << k;
    last_lift = lift;
  }
}

// --- velocities --------------------------------------------------------------

TEST(TrajectoryRecoveryVelocity, FiniteDifferenceUsesThePreviousFrame) {
  Input input = makeInput(1, 5);
  correctRigidly(input, gtsam::Pose3(), {1, 5});
  input.previous.emplace(0, makeInput(0, 0).frames.at(0));

  const auto result = InterpolationTrajectoryRecovery().recover(input);
  for (const auto& [k, state] : result) {
    EXPECT_TRUE(
        gtsam::assert_equal(kLinearVelocity, state.velocity.linear, 1e-9))
        << k;
    // angular velocity about y, in the world frame
    EXPECT_TRUE(gtsam::assert_equal(gtsam::Vector3(0, kYawRate, 0),
                                    state.velocity.angular, 1e-9))
        << k;
  }
}

TEST(TrajectoryRecoveryVelocity, FirstFrameWithoutPreviousKeepsItsVelocity) {
  Input input = makeInput(0, 3);
  input.frames.at(0).v_W.linear = gtsam::Vector3(9, 9, 9);
  correctRigidly(input, gtsam::Pose3(), {0, 3});

  const auto result = InterpolationTrajectoryRecovery().recover(input);
  EXPECT_TRUE(gtsam::assert_equal(gtsam::Vector3(9, 9, 9),
                                  result.at(0).velocity.linear));
}

TEST(TrajectoryRecoveryVelocity, CorrectedVelocitiesAreKept) {
  for (const VelocityMethod method :
       {VelocityMethod::kFiniteDifference, VelocityMethod::kWnoa}) {
    Input input = makeInput(0, 6);
    correctRigidly(input, gtsam::Pose3(), {0, 3, 6});
    Velocity3 v;
    v.linear = gtsam::Vector3(0.5, 0.5, 0.5);
    v.angular = gtsam::Vector3(0.1, 0, 0);
    input.corrected_velocities[3] = v;

    TrajectoryRecovery::Params params;
    params.velocity_method = method;
    const auto result = InterpolationTrajectoryRecovery(params).recover(input);
    EXPECT_TRUE(gtsam::assert_equal(v.linear, result.at(3).velocity.linear));
    EXPECT_TRUE(gtsam::assert_equal(v.angular, result.at(3).velocity.angular));
  }
}

TEST(TrajectoryRecoveryVelocity, WnoaIsExactOnConstantVelocity) {
  Input input = makeInput(0, 10);
  correctRigidly(input, gtsam::Pose3(), {0, 5, 10});

  TrajectoryRecovery::Params params;
  params.velocity_method = VelocityMethod::kWnoa;
  const auto result = InterpolationTrajectoryRecovery(params).recover(input);
  for (const auto& [k, state] : result) {
    EXPECT_TRUE(
        gtsam::assert_equal(kLinearVelocity, state.velocity.linear, 1e-6))
        << k;
  }
}

TEST(TrajectoryRecoveryVelocity, WnoaDoesNotChangePoses) {
  // the two-stage design: the velocity method never moves the poses
  Input input = makeInput(0, 10);
  input.corrected_poses[0] = input.frames.at(0).X_W;
  correctRigidly(input, kCorrection, {5, 10});

  TrajectoryRecovery::Params wnoa;
  wnoa.velocity_method = VelocityMethod::kWnoa;
  const auto with_fd = PgoTrajectoryRecovery().recover(input);
  const auto with_wnoa =
      PgoTrajectoryRecovery(PgoTrajectoryRecovery::PgoParams(), wnoa)
          .recover(input);
  for (const auto& [k, state] : with_fd) {
    EXPECT_TRUE(state.pose.equals(with_wnoa.at(k).pose, 1e-12)) << k;
  }
}

TEST(TrajectoryRecoveryVelocity, WnoaIsSmootherThanFiniteDifference) {
  // noisy positions: frame-to-frame velocity changes are smaller with WNOA
  Input input = makeInput(0, 50);
  std::mt19937 rng(7);
  std::normal_distribution<double> noise(0.0, 0.01);
  for (auto& [k, frame] : input.frames) {
    if (k == 0) continue;
    frame.X_W =
        gtsam::Pose3(frame.X_W.rotation(),
                     frame.X_W.translation() +
                         gtsam::Point3(noise(rng), noise(rng), noise(rng)));
  }
  correctRigidly(input, gtsam::Pose3(), {0, 50});

  auto roughness = [](const TrajectoryRecovery::Result& result) {
    double sum = 0.0;
    const PoseVelocity3* last = nullptr;
    for (const auto& [k, state] : result) {
      if (last) sum += (state.velocity.linear - last->velocity.linear).norm();
      last = &state;
    }
    return sum;
  };

  TrajectoryRecovery::Params wnoa;
  wnoa.velocity_method = VelocityMethod::kWnoa;
  const double fd_roughness =
      roughness(InterpolationTrajectoryRecovery().recover(input));
  const double wnoa_roughness =
      roughness(InterpolationTrajectoryRecovery(wnoa).recover(input));
  // with the poses held exactly the smoothing is modest (about 30% here) and
  // fixed by the WNOA structure; see the note in smoothLinearVelocities
  EXPECT_LT(wnoa_roughness, fd_roughness)
      << "fd " << fd_roughness << " wnoa " << wnoa_roughness;
}

// --- input checks ------------------------------------------------------------

TEST(TrajectoryRecoveryDeathTest, FirstFrameMustBeCorrected) {
  Input input = makeInput(0, 3);
  correctRigidly(input, gtsam::Pose3(), {2});
  EXPECT_DEATH(InterpolationTrajectoryRecovery().recover(input),
               "is not corrected");
}

TEST(TrajectoryRecoveryDeathTest, RelativePoseMustBeLocalAndIntoItsFrame) {
  Input input = makeInput(0, 3);
  correctRigidly(input, gtsam::Pose3(), {0, 3});

  Input wrong_frame = input;
  wrong_frame.frames.at(2).relative.emplace(gtsam::Pose3(),
                                            dyno::ReferenceFrame::GLOBAL, 1, 2);
  EXPECT_DEATH(InterpolationTrajectoryRecovery().recover(wrong_frame), "LOCAL");

  Input wrong_to = input;
  wrong_to.frames.at(2).relative.emplace(gtsam::Pose3(),
                                         dyno::ReferenceFrame::LOCAL, 1, 3);
  EXPECT_DEATH(InterpolationTrajectoryRecovery().recover(wrong_to),
               "is into frame");
}

TEST(TrajectoryRecoveryDeathTest, TimestampsMustIncrease) {
  Input input = makeInput(0, 3);
  input.frames.at(2).timestamp = input.frames.at(1).timestamp;
  correctRigidly(input, gtsam::Pose3(), {0, 3});
  EXPECT_DEATH(InterpolationTrajectoryRecovery().recover(input),
               "Timestamps must increase");
}
