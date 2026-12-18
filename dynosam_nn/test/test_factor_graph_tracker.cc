#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "dynosam_nn/trackers/FactorGraphAssociation.hpp"
#include "dynosam_nn/trackers/FactorGraphObjectTracker.hpp"
#include "dynosam_sensors/CameraParams.hpp"

using namespace dyno;

namespace {

using Association = FactorGraphAssociation;

Association::Object object(float x, double depth) {
  Association::Object o;
  o.box = cv::Rect2f(x, 100, 50, 100);
  o.depth = depth;
  return o;
}

Association::Detection measurement(float x, double depth,
                                   double confidence = 0.9) {
  Association::Detection d;
  d.box = cv::Rect2f(x, 100, 50, 100);
  d.depth = depth;
  d.confidence = confidence;
  return d;
}

Camera::Ptr makeCamera() {
  CameraParams::IntrinsicsCoeffs intrinsics{500.0, 500.0, 320.0, 240.0};
  CameraParams::DistortionCoeffs distortion(4, 0.0);
  CameraParams params(intrinsics, distortion, cv::Size(640, 480), "radtan");
  return std::make_shared<Camera>(params);
}

ObjectDetection detection(int x, int y) {
  ObjectDetection detection;
  detection.bounding_box = cv::Rect(x, y, 40, 40);
  detection.class_name = "car";
  detection.confidence = 0.9f;
  return detection;
}

ObjectTrackingPrior emptyPrior(size_t frame, double t) {
  ObjectTrackingPrior prior;
  prior.frame_id = FrameId(frame);
  prior.timestamp = Timestamp::fromSeconds(t);
  return prior;
}

std::vector<ObjectId> ids(const std::vector<TrackedObjectDetection>& tracked) {
  std::vector<ObjectId> out;
  for (const auto& t : tracked) out.push_back(t.object_id);
  return out;
}

FactorGraphObjectTracker makeTracker() {
  return FactorGraphObjectTracker(
      makeCamera(), std::make_shared<MotionShiftedBoxPredictor>(makeCamera()));
}

}  // namespace

// two people crossing: the boxes alone pick the swapped assignment, depth
// resolves it
TEST(FactorGraphAssociation, CrossingResolvedByDepth) {
  const std::vector<Association::Object> objects{object(100, 3.0),
                                                 object(110, 6.0)};
  const std::vector<Association::Detection> detections{measurement(112, 3.0),
                                                       measurement(102, 6.0)};

  Association::Params no_depth;
  no_depth.use_depth = false;
  EXPECT_THAT(Association(no_depth).associate(objects, detections).association,
              ::testing::ElementsAre(1, 0));

  const auto result = Association().associate(objects, detections);
  EXPECT_THAT(result.association, ::testing::ElementsAre(0, 1));
  EXPECT_GT(result.p_association[0], 0.99);
}

// an undetected object stays present when it is predicted occluded (low P_D)
TEST(FactorGraphAssociation, MissedObjectOccludedOrGone) {
  std::vector<Association::Object> objects{object(100, 3.0)};
  objects[0].p_detect = 0.1;
  const double occluded = Association().associate(objects, {}).p_present[0];
  objects[0].p_detect = 0.95;
  const double visible = Association().associate(objects, {}).p_present[0];
  EXPECT_GT(occluded, 0.85);
  EXPECT_LT(visible, 0.4);
}

// a matching detection, a far confident one (NEW) and a far weak one (CLUTTER)
TEST(FactorGraphAssociation, BirthAndClutter) {
  const std::vector<Association::Object> objects{object(100, 3.0)};
  const std::vector<Association::Detection> detections{
      measurement(101, 3.0), measurement(400, 3.0, 0.9),
      measurement(500, 3.0, 0.2)};
  EXPECT_THAT(
      Association().associate(objects, detections).association,
      ::testing::ElementsAre(0, Association::kNew, Association::kClutter));
}

// a detection truncated at the image border matches the clipped prediction
TEST(FactorGraphAssociation, ClipsPredictedBoxToImage) {
  Association::Object o = object(-40, 3.0);
  const Association::Detection d = measurement(0, 3.0);
  Association::Detection truncated = d;
  truncated.box.width = 10;

  Association::Params clipped;
  clipped.image_size = cv::Size(640, 480);
  const auto with_clipping = Association(clipped).logLikelihood(truncated, o);
  const auto without = Association().logLikelihood(truncated, o);
  ASSERT_TRUE(with_clipping && without);
  EXPECT_GT(*with_clipping, *without + 10.0);
  EXPECT_THAT(Association(clipped).associate({o}, {truncated}).association,
              ::testing::ElementsAre(0));
}

TEST(FactorGraphObjectTracker, MaskDepthIsMedianOfValidPixels) {
  cv::Mat depth(10, 10, CV_64F, cv::Scalar(2.0));
  depth.at<double>(0, 0) = 0.0;   // invalid
  depth.at<double>(0, 1) = 50.0;  // outlier
  cv::Mat mask = cv::Mat::zeros(10, 10, CV_8U);
  mask(cv::Rect(0, 0, 5, 5)).setTo(1);
  EXPECT_DOUBLE_EQ(FactorGraphObjectTracker::maskDepth(
                       depth, mask, cv::Rect(0, 0, 10, 10), 5),
                   2.0);
  EXPECT_TRUE(std::isnan(FactorGraphObjectTracker::maskDepth(
      depth, mask, cv::Rect(0, 0, 10, 10), 100)));
}

// a track is born, confirmed on its second match, and keeps its id
TEST(FactorGraphObjectTracker, ConfirmsOnSecondMatchAndKeepsId) {
  auto tracker = makeTracker();
  EXPECT_TRUE(tracker.track({detection(300, 220)}, emptyPrior(1, 0.0)).empty());
  ASSERT_EQ(tracker.tracks().size(), 1u);
  const ObjectId j = tracker.tracks().front().id;
  for (size_t k = 2; k < 6; k++) {
    const auto tracked =
        tracker.track({detection(300 + 2 * k, 220)}, emptyPrior(k, 0.1 * k));
    EXPECT_THAT(ids(tracked), ::testing::ElementsAre(j)) << "k=" << k;
  }
}

// a track survives a short gap in detections and is deleted after a long one
TEST(FactorGraphObjectTracker, ExistenceDecaysWithoutDetections) {
  auto tracker = makeTracker();
  for (size_t k = 1; k < 4; k++) {
    tracker.track({detection(300, 220)}, emptyPrior(k, 0.1 * k));
  }
  const ObjectId j = tracker.tracks().front().id;
  tracker.track({}, emptyPrior(4, 0.4));
  ASSERT_EQ(tracker.tracks().size(), 1u);
  EXPECT_THAT(ids(tracker.track({detection(300, 220)}, emptyPrior(5, 0.5))),
              ::testing::ElementsAre(j));
  for (size_t k = 6; k < 30; k++) tracker.track({}, emptyPrior(k, 0.1 * k));
  EXPECT_TRUE(tracker.tracks().empty());
}

// with the estimated object state, the track is predicted from it and follows
// a 200 px jump
TEST(FactorGraphObjectTracker, FollowsLargeMotionWithPrior) {
  auto tracker = makeTracker();
  tracker.track({detection(300, 220)}, emptyPrior(1, 1.0));
  const ObjectId j = tracker.tracks().front().id;

  // object j estimated at t = 1 s, 10 m ahead, moving 4 m/s to the right
  ObjectTrackingPrior prior = emptyPrior(2, 2.0);
  ObjectTrackingPrior::Object state;
  state.L_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0, 0, 10));
  state.timestamp = Timestamp::fromSeconds(1.0);
  state.twist_L << 0, 0, 0, 4.0, 0, 0;
  for (int u = -2; u <= 2; u++) {
    for (int v = -2; v <= 2; v++) state.m_L.emplace_back(0.2 * u, 0.2 * v, 0);
  }
  prior.objects.emplace(j, state);

  EXPECT_THAT(ids(tracker.track({detection(500, 220)}, prior)),
              ::testing::ElementsAre(j));
  EXPECT_TRUE(tracker.lastDebugFrame().objects.front().from_3d);
}
