#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <gtsam/base/TestableAssertions.h>

#include <memory>
#include <vector>

#include "dynosam_nn/trackers/ObjectBoxPredictor.hpp"
#include "dynosam_sensors/CameraParams.hpp"

using namespace dyno;

namespace {

constexpr double kFx = 500.0;

Camera::Ptr makeCamera() {
  CameraParams::IntrinsicsCoeffs intrinsics{kFx, kFx, 320.0, 240.0};
  CameraParams::DistortionCoeffs distortion(4, 0.0);
  CameraParams params(intrinsics, distortion, cv::Size(640, 480), "radtan");
  return std::make_shared<Camera>(params);
}

// a planar 5x5 grid of landmarks (z = 0 in the object frame), so every
// landmark is at the same depth when the object faces the camera
std::vector<gtsam::Point3> planarLandmarks() {
  std::vector<gtsam::Point3> m_L;
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      m_L.emplace_back(0.2 * i, 0.2 * j, 0.0);
    }
  }
  return m_L;
}

// object 10 m in front of a camera at the origin, last estimated at t = 1 s
ObjectTrackingPrior::Object objectAhead(const gtsam::Vector3& linear_velocity) {
  ObjectTrackingPrior::Object object;
  object.L_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0, 0, 10));
  object.X_W = gtsam::Pose3();
  object.timestamp = Timestamp::fromSeconds(1.0);
  object.twist_L << 0, 0, 0, linear_velocity;
  object.m_L = planarLandmarks();
  return object;
}

// image k at t = 2 s, camera still at the origin
ObjectTrackingPrior priorAt2s() {
  ObjectTrackingPrior prior;
  prior.frame_id = FrameId(2);
  prior.timestamp = Timestamp::fromSeconds(2.0);
  prior.X_W_k = gtsam::Pose3();
  return prior;
}

void expectRectNear(const cv::Rect2f& expected, const cv::Rect2f& actual,
                    double tol = 1e-3) {
  EXPECT_NEAR(expected.x, actual.x, tol);
  EXPECT_NEAR(expected.y, actual.y, tol);
  EXPECT_NEAR(expected.width, actual.width, tol);
  EXPECT_NEAR(expected.height, actual.height, tol);
}

}  // namespace

TEST(ObjectBoxPredictor, PredictObjectPoseUsesBodyTwist) {
  ObjectTrackingPrior::Object object = objectAhead({1.0, 0.0, 2.0});
  object.L_W = gtsam::Pose3(gtsam::Rot3::Ry(0.3), gtsam::Point3(1, 2, 10));
  object.twist_L << 0.0, 0.4, 0.0, 1.0, 0.0, 2.0;
  const gtsam::Pose3 expected =
      object.L_W * gtsam::Pose3::Expmap(object.twist_L * 0.5);
  EXPECT_TRUE(gtsam::assert_equal(
      expected, predictObjectPose(object, Timestamp::fromSeconds(1.5)), 1e-9));
}

TEST(ObjectBoxPredictor, ProjectLandmarksSkipsPointsBehindOrOutside) {
  const Camera::Ptr camera = makeCamera();
  const std::vector<gtsam::Point3> m_L{
      {0, 0, 10}, {0, 0, -10}, {100, 0, 10}};  // in view, behind, outside
  const auto pixels =
      projectLandmarks(*camera, gtsam::Pose3(), gtsam::Pose3(), m_L);
  ASSERT_EQ(pixels.size(), 1u);
  EXPECT_EQ(pixels.begin()->first, 0u);
  EXPECT_NEAR(pixels.begin()->second.x(), 320.0, 1e-9);
}

TEST(ObjectBoxPredictor, LandmarksBoxContainsProjectedPoints) {
  const Camera::Ptr camera = makeCamera();
  const ProjectedLandmarksBoxPredictor predictor(camera);
  const ObjectTrackingPrior::Object object = objectAhead({1.0, 0.0, 0.0});
  const ObjectTrackingPrior prior = priorAt2s();

  const std::optional<cv::Rect2f> box =
      predictor.predict(prior, object, std::nullopt);
  ASSERT_TRUE(box);
  // after 1 s at 1 m/s lateral: grid centre at x = 1 m, depth 10 m
  // -> u from 320 + 500 * (1 - 0.4) / 10 to 320 + 500 * (1 + 0.4) / 10
  expectRectNear(cv::Rect2f(350.0f, 220.0f, 40.0f, 40.0f), *box);
}

TEST(ObjectBoxPredictor, MotionShiftTranslatesForLateralMotion) {
  const Camera::Ptr camera = makeCamera();
  const MotionShiftedBoxPredictor predictor(camera);
  const ObjectTrackingPrior::Object object = objectAhead({1.0, 0.0, 0.0});

  // 1 m lateral at 10 m: 50 px to the right, same size
  const cv::Rect2f track_box(290.0f, 200.0f, 60.0f, 80.0f);
  const std::optional<cv::Rect2f> box =
      predictor.predict(priorAt2s(), object, track_box);
  ASSERT_TRUE(box);
  expectRectNear(cv::Rect2f(340.0f, 200.0f, 60.0f, 80.0f), *box);
}

TEST(ObjectBoxPredictor, MotionShiftScalesWithDepth) {
  const Camera::Ptr camera = makeCamera();
  const MotionShiftedBoxPredictor predictor(camera);
  // from 10 m to 5 m depth along the camera axis: twice the size, same centre
  const ObjectTrackingPrior::Object object = objectAhead({0.0, 0.0, -5.0});

  const cv::Rect2f track_box(300.0f, 220.0f, 40.0f, 40.0f);
  const std::optional<cv::Rect2f> box =
      predictor.predict(priorAt2s(), object, track_box);
  ASSERT_TRUE(box);
  expectRectNear(cv::Rect2f(280.0f, 200.0f, 80.0f, 80.0f), *box);
}

TEST(ObjectBoxPredictor, NoPredictionWithoutEnoughData) {
  const Camera::Ptr camera = makeCamera();
  const ObjectTrackingPrior prior = priorAt2s();
  const cv::Rect2f track_box(300.0f, 220.0f, 40.0f, 40.0f);

  // more points required than the object has
  const ObjectTrackingPrior::Object object = objectAhead({0, 0, 0});
  EXPECT_FALSE(ProjectedLandmarksBoxPredictor(camera, 30)
                   .predict(prior, object, std::nullopt));
  EXPECT_FALSE(
      MotionShiftedBoxPredictor(camera, 30).predict(prior, object, track_box));

  // object behind the camera
  ObjectTrackingPrior::Object behind = object;
  behind.L_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0, 0, -10));
  EXPECT_FALSE(ProjectedLandmarksBoxPredictor(camera).predict(prior, behind,
                                                              std::nullopt));
  EXPECT_FALSE(
      MotionShiftedBoxPredictor(camera).predict(prior, behind, track_box));

  // motion shift needs the track's box
  EXPECT_FALSE(
      MotionShiftedBoxPredictor(camera).predict(prior, object, std::nullopt));
}
