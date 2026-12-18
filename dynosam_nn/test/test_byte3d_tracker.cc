#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "dynosam_nn/trackers/Byte3DObjectTracker.hpp"
#include "dynosam_sensors/CameraParams.hpp"

using namespace dyno;

namespace {

Camera::Ptr makeCamera() {
  CameraParams::IntrinsicsCoeffs intrinsics{500.0, 500.0, 320.0, 240.0};
  CameraParams::DistortionCoeffs distortion(4, 0.0);
  CameraParams params(intrinsics, distortion, cv::Size(640, 480), "radtan");
  return std::make_shared<Camera>(params);
}

// 5x5 planar grid, +-0.4 m: 40 px wide at 10 m depth
gtsam::Point3Vector planarLandmarks() {
  gtsam::Point3Vector m_L;
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      m_L.emplace_back(0.2 * i, 0.2 * j, 0.0);
    }
  }
  return m_L;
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

// object j estimated at t = 1 s, 10 m ahead, moving 4 m/s to the right: its
// landmarks move 200 px between t = 1 s and t = 2 s
ObjectTrackingPrior priorWithFastObject(ObjectId j) {
  ObjectTrackingPrior prior = emptyPrior(2, 2.0);
  ObjectTrackingPrior::Object object;
  object.L_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0, 0, 10));
  object.X_W = gtsam::Pose3();
  object.timestamp = Timestamp::fromSeconds(1.0);
  object.twist_L << 0, 0, 0, 4.0, 0, 0;
  object.m_L = planarLandmarks();
  prior.objects.emplace(j, object);
  return prior;
}

// tracks a detection at the object's first position (t = 1 s), then the
// detection 200 px further (t = 2 s) with the prior; returns the ids
std::pair<ObjectId, std::vector<ObjectId>> trackFastObject(
    Byte3DObjectTracker& tracker) {
  const auto first = tracker.track({detection(300, 220)}, emptyPrior(1, 1.0));
  CHECK_EQ(first.size(), 1u);
  const ObjectId j = first.front().object_id;

  const auto second =
      tracker.track({detection(500, 220)}, priorWithFastObject(j));
  std::vector<ObjectId> ids;
  for (const auto& tracked : second) ids.push_back(tracked.object_id);
  return {j, ids};
}

}  // namespace

TEST(Byte3DObjectTracker, LandmarksPredictionKeepsFastObject) {
  const Camera::Ptr camera = makeCamera();
  Byte3DObjectTracker tracker(
      camera, std::make_shared<ProjectedLandmarksBoxPredictor>(camera));
  const auto [j, ids] = trackFastObject(tracker);
  EXPECT_THAT(ids, ::testing::ElementsAre(j));
}

TEST(Byte3DObjectTracker, MotionShiftPredictionKeepsFastObject) {
  const Camera::Ptr camera = makeCamera();
  Byte3DObjectTracker tracker(
      camera, std::make_shared<MotionShiftedBoxPredictor>(camera));
  const auto [j, ids] = trackFastObject(tracker);
  EXPECT_THAT(ids, ::testing::ElementsAre(j));
}

TEST(Byte3DObjectTracker, WithoutPriorBehavesAsByteTrack) {
  const Camera::Ptr camera = makeCamera();
  Byte3DObjectTracker tracker(
      camera, std::make_shared<ProjectedLandmarksBoxPredictor>(camera));
  const ObjectId j = tracker.track({detection(300, 220)}).front().object_id;
  // the 200 px jump is not associated without a prediction
  for (const auto& tracked : tracker.track({detection(500, 220)})) {
    EXPECT_NE(tracked.object_id, j);
  }
}

TEST(Byte3DObjectTracker, WritesDebugImageAndCsv) {
  const std::filesystem::path folder =
      std::filesystem::path(::testing::TempDir()) / "byte3d_tracker_debug";
  std::filesystem::remove_all(folder);

  const Camera::Ptr camera = makeCamera();
  Byte3DObjectTracker tracker(
      camera, std::make_shared<ProjectedLandmarksBoxPredictor>(camera),
      folder.string());
  const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));

  tracker.track({detection(300, 220)}, emptyPrior(1, 1.0));
  tracker.writeDebugOutput(image);
  const ObjectId j = tracker.lastDebugFrame().tracked.front().object_id;
  tracker.track({detection(500, 220)}, priorWithFastObject(j));
  tracker.writeDebugOutput(image);

  EXPECT_TRUE(std::filesystem::exists(folder / "frame_000001.png"));
  EXPECT_TRUE(std::filesystem::exists(folder / "frame_000002.png"));
  EXPECT_TRUE(std::filesystem::exists(folder / "masks" / "frame_000002.png"));

  // offline association inputs: object j at frame 2, 25 landmarks at 10 m
  std::ifstream objects(folder / "objects.csv");
  std::vector<std::string> object_lines;
  for (std::string line; std::getline(objects, line);) {
    object_lines.push_back(line);
  }
  ASSERT_EQ(object_lines.size(), 2u);
  EXPECT_THAT(object_lines[1], ::testing::HasSubstr(",10,1,25"));
  std::ifstream detections(folder / "detections.csv");
  size_t num_detection_lines = 0;
  for (std::string line; std::getline(detections, line);) {
    num_detection_lines++;
  }
  EXPECT_EQ(num_detection_lines, 3u);

  // header, the new track of frame 1, the 3D-matched track of frame 2
  std::ifstream csv(folder / "tracker_debug.csv");
  std::vector<std::string> lines;
  for (std::string line; std::getline(csv, line);) lines.push_back(line);
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_THAT(lines[1], ::testing::HasSubstr(",new,"));
  EXPECT_THAT(lines[2], ::testing::HasSubstr(",matched_high,"));
  // 25 landmarks in view at frame 2
  EXPECT_THAT(lines[2], ::testing::EndsWith(",25"));
}

// a static object hidden for 20 frames, then detected where it was
static bool keepsIdThroughLongOcclusion(std::optional<size_t> max_frames_lost) {
  const Camera::Ptr camera = makeCamera();
  Byte3DObjectTracker tracker(
      camera, std::make_shared<MotionShiftedBoxPredictor>(camera), "",
      max_frames_lost);
  const ObjectId j = tracker.track({detection(300, 220)}, emptyPrior(1, 1.0))
                         .front()
                         .object_id;
  tracker.track({detection(300, 220)}, emptyPrior(2, 2.0));

  ObjectTrackingPrior::Object object;
  object.L_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0, 0, 10));
  object.timestamp = Timestamp::fromSeconds(2.0);
  object.twist_L.setZero();
  object.m_L = planarLandmarks();
  for (size_t k = 3; k < 23; k++) {
    ObjectTrackingPrior prior = emptyPrior(k, static_cast<double>(k));
    prior.objects.emplace(j, object);
    tracker.track({}, prior);
  }
  ObjectTrackingPrior prior = emptyPrior(23, 23.0);
  prior.objects.emplace(j, object);
  const auto tracked = tracker.track({detection(300, 220)}, prior);
  return tracked.size() == 1u && tracked.front().object_id == j;
}

TEST(Byte3DObjectTracker, LostTrackLifetime) {
  // ByteTrack's default removes the track after 15 frames lost
  EXPECT_FALSE(keepsIdThroughLongOcclusion(std::nullopt));
  EXPECT_TRUE(keepsIdThroughLongOcclusion(30));
}

TEST(Byte3DObjectTracker, MotionShiftUsesBoxOfLastEstimate) {
  // the track is matched at t = 1 s and t = 2 s, but the object's last
  // estimate is at t = 1 s: the box of that image must be shifted
  const Camera::Ptr camera = makeCamera();
  Byte3DObjectTracker tracker(
      camera, std::make_shared<MotionShiftedBoxPredictor>(camera));
  const ObjectId j = tracker.track({detection(300, 220)}, emptyPrior(1, 1.0))
                         .front()
                         .object_id;
  tracker.track({detection(300, 220)}, emptyPrior(2, 2.0));

  // estimate at t = 1 s moving 2 m/s: 200 px by t = 3 s
  ObjectTrackingPrior prior = emptyPrior(3, 3.0);
  ObjectTrackingPrior::Object object;
  object.L_W = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0, 0, 10));
  object.timestamp = Timestamp::fromSeconds(1.0);
  object.twist_L << 0, 0, 0, 2.0, 0, 0;
  object.m_L = planarLandmarks();
  prior.objects.emplace(j, object);

  const auto tracked = tracker.track({detection(500, 220)}, prior);
  ASSERT_EQ(tracked.size(), 1u);
  EXPECT_EQ(tracked.front().object_id, j);
  const auto& prediction = tracker.lastDebugFrame().predictions.at(j);
  ASSERT_TRUE(prediction.box);
  EXPECT_NEAR(prediction.box->x, 500.0f, 1e-3);
}
