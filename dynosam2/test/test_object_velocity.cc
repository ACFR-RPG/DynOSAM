#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <gtsam/base/TestableAssertions.h>

#include <memory>

#include "dynosam2/estimator/DoGraph.hpp"
#include "dynosam2/frontend/Utils.hpp"
#include "dynosam_sensors/Camera.hpp"
#include "dynosam_sensors/CameraParams.hpp"

using dyno::FrameId;
using dyno::ObjectId;
using dyno::Timestamp;

using namespace dyno2;

namespace {

constexpr double kTol = 1e-9;
constexpr double kDt = 0.1;  // [s] between frames

// constant body twist of a turning car (OpenCV axes: z forward, y down):
// 5 m/s forward with a 0.4 rad/s yaw rate about the body y axis
Velocity3 carVelocity() {
  return Velocity3{Eigen::Vector3d(0.0, 0.0, 5.0),
                   Eigen::Vector3d(0.0, 0.4, 0.0)};
}

const gtsam::Pose3 kL_W_0(gtsam::Rot3::RzRyRx(0.1, -0.3, 0.2),
                          gtsam::Point3(1.0, -0.5, 8.0));

// object pose at time t moving with the constant body twist
gtsam::Pose3 carPose(double t) {
  return kL_W_0 * gtsam::Pose3::Expmap(carVelocity().twist() * t);
}

void expectVelocityEqual(const Velocity3& expected, const Velocity3& actual,
                         double tol = kTol) {
  EXPECT_TRUE(gtsam::assert_equal(gtsam::Vector(expected.linear),
                                  gtsam::Vector(actual.linear), tol));
  EXPECT_TRUE(gtsam::assert_equal(gtsam::Vector(expected.angular),
                                  gtsam::Vector(actual.angular), tol));
}

dyno::Camera::Ptr makeCamera() {
  dyno::CameraParams::IntrinsicsCoeffs intrinsics{554.256, 554.256, 320.0,
                                                  240.0};
  dyno::CameraParams::DistortionCoeffs distortion(4, 0.0);
  dyno::CameraParams params(intrinsics, distortion, cv::Size(640, 480),
                            "radtan");
  params.setDepthParams(0.1);
  return std::make_shared<dyno::Camera>(params);
}

// DoGraph with access to its states, to stand in for a BA refinement of a
// pose (DoGraphEstimator::optimize writes L_W_k the same way)
class TestDoGraph : public DoGraph {
 public:
  using DoGraph::DoGraph;
  void setPose(FrameId frame_id, const gtsam::Pose3& L_W_k) {
    states_.at(frame_id).L_W_k = L_W_k;
  }
  const DOGraphState& last() const { return lastState(); }
};

const ObjectId kObject(1);

DoFrame::Ptr makeFrame(FrameId frame_id, double t) {
  return std::make_shared<DoFrame>(frame_id, Timestamp::fromSeconds(t),
                                   kObject);
}

// propagates the object from its last state to frame_id (camera at identity,
// so the motion G_i_ij in the camera frame is the motion H_W_ij in W)
void propagate(TestDoGraph& graph, FrameId frame_id, double t,
               const gtsam::Pose3& L_W_j) {
  const DOGraphState& last = graph.last();
  const gtsam::Pose3 H_W_ij = L_W_j * last.L_W_k.inverse();
  const dyno::Motion3ReferenceFrame G_i_ij(H_W_ij, dyno::ReferenceFrame::GLOBAL,
                                           last.frameId(), frame_id);
  graph.initalizeStatesPropogate(makeFrame(frame_id, t), G_i_ij,
                                 gtsam::Pose3::Identity(),
                                 gtsam::Pose3::Identity());
}

}  // namespace

// --- computeBodyVelocity / predictPoseBodyVelocity ---------------------------

TEST(ObjectVelocity, BodyVelocityOfConstantTwistTrajectory) {
  // any pair of poses on the trajectory gives back the same body twist
  const Velocity3 v_01 = computeBodyVelocity(carPose(0.0), carPose(kDt),
                                             Timestamp::fromSeconds(kDt));
  const Velocity3 v_35 = computeBodyVelocity(carPose(3 * kDt), carPose(5 * kDt),
                                             Timestamp::fromSeconds(2 * kDt));
  expectVelocityEqual(carVelocity(), v_01);
  expectVelocityEqual(carVelocity(), v_35);
}

TEST(ObjectVelocity, PredictionRoundTrip) {
  // predicting with the computed velocity over the same time gives the pose
  const Timestamp dt = Timestamp::fromSeconds(kDt);
  const gtsam::Pose3 L_a(gtsam::Rot3::RzRyRx(0.3, 0.1, -0.2),
                         gtsam::Point3(2.0, 1.0, 4.0));
  const gtsam::Pose3 L_b(gtsam::Rot3::RzRyRx(0.35, 0.2, -0.1),
                         gtsam::Point3(2.4, 0.9, 4.6));
  const Velocity3 v = computeBodyVelocity(L_a, L_b, dt);
  EXPECT_TRUE(
      gtsam::assert_equal(L_b, predictPoseBodyVelocity(L_a, v, dt), kTol));
}

TEST(ObjectVelocity, PredictionFollowsTheArc) {
  // a turning object keeps turning: the prediction stays on the trajectory
  const Velocity3 v = computeBodyVelocity(carPose(0.0), carPose(kDt),
                                          Timestamp::fromSeconds(kDt));
  const gtsam::Pose3 L_pred =
      predictPoseBodyVelocity(carPose(kDt), v, Timestamp::fromSeconds(4 * kDt));
  EXPECT_TRUE(gtsam::assert_equal(carPose(5 * kDt), L_pred, 1e-8));
}

TEST(ObjectVelocity, EqualTimeStepMatchesWorldMotion) {
  // with an equal time step, constant body velocity gives the same pose as
  // applying the last world motion again: H_W_km2_km1 * L_W_km1
  const gtsam::Pose3 L_km2(gtsam::Rot3::RzRyRx(0.0, 0.2, 0.1),
                           gtsam::Point3(0.0, 0.0, 6.0));
  const gtsam::Pose3 L_km1(gtsam::Rot3::RzRyRx(0.05, 0.3, 0.1),
                           gtsam::Point3(0.3, -0.1, 6.5));
  const gtsam::Pose3 H_W_km2_km1 = L_km1 * L_km2.inverse();
  const Timestamp dt = Timestamp::fromSeconds(kDt);

  const Velocity3 v = computeBodyVelocity(L_km2, L_km1, dt);
  EXPECT_TRUE(gtsam::assert_equal(H_W_km2_km1 * L_km1,
                                  predictPoseBodyVelocity(L_km1, v, dt), kTol));
  // twice the time is the motion applied twice
  EXPECT_TRUE(gtsam::assert_equal(
      H_W_km2_km1 * H_W_km2_km1 * L_km1,
      predictPoseBodyVelocity(L_km1, v, Timestamp::fromSeconds(2 * kDt)),
      kTol));
}

TEST(ObjectVelocity, InvalidTimeThrows) {
  const gtsam::Pose3 L = carPose(0.0);
  EXPECT_THROW(computeBodyVelocity(L, L, Timestamp()), std::invalid_argument);
  EXPECT_THROW(computeBodyVelocity(L, L, Timestamp::fromSeconds(-kDt)),
               std::invalid_argument);
  EXPECT_THROW(
      predictPoseBodyVelocity(L, carVelocity(), Timestamp::fromSeconds(-kDt)),
      std::invalid_argument);
}

// --- DoGraph::getMotion / getBodyVelocity ------------------------------------

TEST(ObjectVelocity, DoGraphMotionAndVelocityFromPoses) {
  TestDoGraph graph(makeCamera(), kObject);
  // anchor at frame 1, then frames 2 and 4 (the object is missed at 3)
  graph.initalizeNewAnchorState(makeFrame(FrameId(1), 1 * kDt), carPose(0.0));
  propagate(graph, FrameId(2), 2 * kDt, carPose(kDt));
  propagate(graph, FrameId(4), 4 * kDt, carPose(3 * kDt));

  // anchor: identity motion from 1 to 1, no velocity
  const dyno::Motion3ReferenceFrame H_1 = graph.getMotion(FrameId(1));
  EXPECT_EQ(H_1.from(), FrameId(1));
  EXPECT_EQ(H_1.to(), FrameId(1));
  EXPECT_TRUE(gtsam::assert_equal(gtsam::Pose3::Identity(), H_1.estimate()));
  Velocity3 v;
  EXPECT_FALSE(graph.getBodyVelocity(FrameId(1), v));

  // frame 2: motion from the anchor, velocity of the trajectory
  const dyno::Motion3ReferenceFrame H_2 = graph.getMotion(FrameId(2));
  EXPECT_EQ(H_2.from(), FrameId(1));
  EXPECT_EQ(H_2.to(), FrameId(2));
  EXPECT_TRUE(gtsam::assert_equal(carPose(kDt) * carPose(0.0).inverse(),
                                  H_2.estimate(), kTol));
  ASSERT_TRUE(graph.getBodyVelocity(FrameId(2), v));
  expectVelocityEqual(carVelocity(), v, 1e-8);

  // frame 4: from the object's previous state (2), over the 2-frame gap
  const dyno::Motion3ReferenceFrame H_4 = graph.getMotion(FrameId(4));
  EXPECT_EQ(H_4.from(), FrameId(2));
  EXPECT_EQ(H_4.to(), FrameId(4));
  ASSERT_TRUE(graph.getBodyVelocity(FrameId(4), v));
  expectVelocityEqual(carVelocity(), v, 1e-8);

  // no state, no velocity
  EXPECT_FALSE(graph.getBodyVelocity(FrameId(3), v));
}

TEST(ObjectVelocity, DoGraphFollowsRefinedPoses) {
  TestDoGraph graph(makeCamera(), kObject);
  graph.initalizeNewAnchorState(makeFrame(FrameId(1), 1 * kDt), carPose(0.0));
  propagate(graph, FrameId(2), 2 * kDt, carPose(kDt));
  propagate(graph, FrameId(3), 3 * kDt, carPose(2 * kDt));

  // refine the middle pose: the motions and velocities into and out of it
  // follow, as they are computed from the poses
  const gtsam::Pose3 L_2_refined =
      carPose(kDt) *
      gtsam::Pose3(gtsam::Rot3::Ry(0.02), gtsam::Point3(0.05, 0, 0.1));
  graph.setPose(FrameId(2), L_2_refined);

  EXPECT_TRUE(gtsam::assert_equal(L_2_refined * carPose(0.0).inverse(),
                                  graph.getMotion(FrameId(2)).estimate(),
                                  kTol));
  EXPECT_TRUE(gtsam::assert_equal(carPose(2 * kDt) * L_2_refined.inverse(),
                                  graph.getMotion(FrameId(3)).estimate(),
                                  kTol));
  Velocity3 v;
  ASSERT_TRUE(graph.getBodyVelocity(FrameId(3), v));
  expectVelocityEqual(computeBodyVelocity(L_2_refined, carPose(2 * kDt),
                                          Timestamp::fromSeconds(kDt)),
                      v);
}

TEST(ObjectVelocity, DoGraphNoMotionAcrossNewAnchor) {
  TestDoGraph graph(makeCamera(), kObject);
  graph.initalizeNewAnchorState(makeFrame(FrameId(1), 1 * kDt), carPose(0.0));
  propagate(graph, FrameId(2), 2 * kDt, carPose(kDt));
  // a new anchor at frame 2 redefines the object frame (centroid, identity
  // rotation, as Frontend does): it must not be differenced against frame 1
  const gtsam::Pose3 L_2_centroid(gtsam::Rot3::Identity(),
                                  carPose(kDt).translation());
  graph.initalizeNewAnchorState(graph.getFramePtr(FrameId(2)), L_2_centroid);
  // frame 3 continues in the new object frame
  const gtsam::Pose3 L_3 =
      L_2_centroid * gtsam::Pose3::Expmap(carVelocity().twist() * kDt);
  propagate(graph, FrameId(3), 3 * kDt, L_3);

  Velocity3 v;
  EXPECT_FALSE(graph.getBodyVelocity(FrameId(2), v));
  const dyno::Motion3ReferenceFrame H_2 = graph.getMotion(FrameId(2));
  EXPECT_EQ(H_2.from(), FrameId(2));
  EXPECT_TRUE(gtsam::assert_equal(gtsam::Pose3::Identity(), H_2.estimate()));

  // frame 3: from the new anchor only
  EXPECT_EQ(graph.getMotion(FrameId(3)).from(), FrameId(2));
  ASSERT_TRUE(graph.getBodyVelocity(FrameId(3), v));
  expectVelocityEqual(carVelocity(), v, 1e-8);
}
