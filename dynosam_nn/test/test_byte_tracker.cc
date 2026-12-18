#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <unordered_map>
#include <vector>

#include "dynosam_nn/trackers/byte_tracker/ByteTracker.hpp"

using byte_track::ByteTracker;
using byte_track::Rect;
using byte_track::STrackPtr;

namespace {

// a confident detection: high enough to start and match tracks
dyno::ObjectDetection detectionAt(int x, int y) {
  dyno::ObjectDetection detection;
  detection.bounding_box = cv::Rect(x, y, 50, 50);
  detection.class_name = "car";
  detection.confidence = 0.9f;
  return detection;
}

Rect<float> rectAt(float x, float y) { return Rect<float>(x, y, 50, 50); }

}  // namespace

TEST(ByteTracker, FarJumpWithoutPredictionStartsNewTrack) {
  ByteTracker tracker;
  const std::vector<STrackPtr> tracks_1 = tracker.update({detectionAt(0, 0)});
  ASSERT_EQ(tracks_1.size(), 1u);
  const size_t id = tracks_1.front()->getTrackId();

  // the object moved 200 px: no overlap with the Kalman-predicted box, so the
  // detection is not associated with the existing track
  const std::vector<STrackPtr> tracks_2 = tracker.update({detectionAt(200, 0)});
  for (const STrackPtr& track : tracks_2) {
    EXPECT_NE(track->getTrackId(), id);
  }
}

TEST(ByteTracker, PredictedRectKeepsTrackThroughFarJump) {
  ByteTracker tracker;
  const std::vector<STrackPtr> tracks_1 = tracker.update({detectionAt(0, 0)});
  ASSERT_EQ(tracks_1.size(), 1u);
  const size_t id = tracks_1.front()->getTrackId();

  // a predicted box where the object went: the detection matches the track
  const std::unordered_map<size_t, Rect<float>> predicted_rects{
      {id, rectAt(195, 0)}};
  const std::vector<STrackPtr> tracks_2 =
      tracker.update({detectionAt(200, 0)}, predicted_rects);
  ASSERT_EQ(tracks_2.size(), 1u);
  EXPECT_EQ(tracks_2.front()->getTrackId(), id);
  // the Kalman filter was updated with the matched detection: its box moved
  // towards it
  EXPECT_GT(tracks_2.front()->getRect().x(), 100.0f);
}

TEST(ByteTracker, PredictedRectOnlyAppliesToOneUpdate) {
  ByteTracker tracker;
  const size_t id = tracker.update({detectionAt(0, 0)}).front()->getTrackId();
  const std::vector<STrackPtr> tracks =
      tracker.update({detectionAt(200, 0)}, {{id, rectAt(195, 0)}});
  ASSERT_EQ(tracks.size(), 1u);

  // after the update, association uses the track's own box again
  const Rect<float>& association = tracks.front()->getAssociationRect();
  const Rect<float>& kalman = tracks.front()->getRect();
  EXPECT_EQ(association.x(), kalman.x());
  EXPECT_EQ(association.y(), kalman.y());
  EXPECT_EQ(association.width(), kalman.width());
  EXPECT_EQ(association.height(), kalman.height());
}

TEST(ByteTracker, PredictedRectForUnknownTrackIsIgnored) {
  ByteTracker tracker;
  const size_t id = tracker.update({detectionAt(0, 0)}).front()->getTrackId();
  // a box for a track id that does not exist changes nothing
  const std::vector<STrackPtr> tracks =
      tracker.update({detectionAt(5, 0)}, {{id + 100, rectAt(500, 500)}});
  ASSERT_EQ(tracks.size(), 1u);
  EXPECT_EQ(tracks.front()->getTrackId(), id);
}
