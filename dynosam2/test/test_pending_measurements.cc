#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <set>

#include "dynosam2/estimator/GraphStager.hpp"

using namespace dyno2;
using dyno::KeypointIdentifier;
using ::testing::UnorderedElementsAre;
using ::testing::UnorderedElementsAreArray;

namespace {
// measurement of landmark tid at frame fid, on the static background
KeypointIdentifier bg(dyno::FrameId fid, dyno::TrackletId tid) {
  return KeypointIdentifier(fid, tid, dyno::background_label);
}
}  // namespace

TEST(PendingMeasurements, AddAndContains) {
  PendingMeasurements pending;
  EXPECT_TRUE(pending.empty());

  EXPECT_TRUE(pending.add(bg(FrameId(1), TrackletId(10))));
  EXPECT_TRUE(pending.add(bg(FrameId(2), TrackletId(10))));
  EXPECT_TRUE(pending.add(bg(FrameId(2), TrackletId(11))));

  EXPECT_EQ(pending.size(), 3u);
  EXPECT_TRUE(pending.contains(bg(FrameId(1), TrackletId(10))));
  EXPECT_FALSE(pending.contains(bg(FrameId(1), TrackletId(11))));
  EXPECT_EQ(pending.count(TrackletId(10)), 2u);
  EXPECT_EQ(pending.count(TrackletId(11)), 1u);
  EXPECT_EQ(pending.count(TrackletId(12)), 0u);
}

TEST(PendingMeasurements, DuplicateAddChangesNothing) {
  PendingMeasurements pending;
  EXPECT_TRUE(pending.add(bg(FrameId(1), TrackletId(10))));
  EXPECT_FALSE(pending.add(bg(FrameId(1), TrackletId(10))));
  EXPECT_EQ(pending.size(), 1u);
  EXPECT_EQ(pending.count(TrackletId(10)), 1u);
}

TEST(PendingMeasurements, RemoveKeepsLandmarkIndexInStep) {
  PendingMeasurements pending;
  pending.add(bg(FrameId(1), TrackletId(10)));
  pending.add(bg(FrameId(2), TrackletId(10)));

  EXPECT_TRUE(pending.remove(bg(FrameId(1), TrackletId(10))));
  EXPECT_FALSE(pending.contains(bg(FrameId(1), TrackletId(10))));
  EXPECT_EQ(pending.count(TrackletId(10)), 1u);

  // not pending (any more): nothing changes
  EXPECT_FALSE(pending.remove(bg(FrameId(1), TrackletId(10))));
  EXPECT_FALSE(pending.remove(bg(FrameId(5), TrackletId(99))));
  EXPECT_EQ(pending.size(), 1u);

  // last measurement of the landmark: the landmark leaves the index
  EXPECT_TRUE(pending.remove(bg(FrameId(2), TrackletId(10))));
  EXPECT_EQ(pending.count(TrackletId(10)), 0u);
  EXPECT_TRUE(pending.empty());
}

TEST(PendingMeasurements, RemoveLandmark) {
  PendingMeasurements pending;
  pending.add(bg(FrameId(1), TrackletId(10)));
  pending.add(bg(FrameId(2), TrackletId(10)));
  pending.add(bg(FrameId(3), TrackletId(10)));
  pending.add(bg(FrameId(1), TrackletId(11)));

  EXPECT_EQ(pending.removeLandmark(TrackletId(10)), 3u);
  EXPECT_EQ(pending.count(TrackletId(10)), 0u);
  EXPECT_THAT(pending.toVector(),
              UnorderedElementsAre(bg(FrameId(1), TrackletId(11))));

  EXPECT_EQ(pending.removeLandmark(TrackletId(10)), 0u);
  EXPECT_EQ(pending.removeLandmark(TrackletId(99)), 0u);
}

TEST(PendingMeasurements, RenameLandmarkMovesMeasurements) {
  PendingMeasurements pending;
  pending.add(bg(FrameId(1), TrackletId(10)));
  pending.add(bg(FrameId(2), TrackletId(10)));
  pending.add(bg(FrameId(3), TrackletId(20)));
  pending.add(bg(FrameId(1), TrackletId(30)));

  EXPECT_TRUE(pending.renameLandmark(TrackletId(10), TrackletId(20)));

  EXPECT_EQ(pending.count(TrackletId(10)), 0u);
  EXPECT_EQ(pending.count(TrackletId(20)), 3u);
  EXPECT_THAT(pending.toVector(),
              UnorderedElementsAre(bg(FrameId(1), TrackletId(20)),
                                   bg(FrameId(2), TrackletId(20)),
                                   bg(FrameId(3), TrackletId(20)),
                                   bg(FrameId(1), TrackletId(30))));

  // the renamed measurements can be removed by their new id
  EXPECT_TRUE(pending.remove(bg(FrameId(1), TrackletId(20))));
  EXPECT_FALSE(pending.contains(bg(FrameId(1), TrackletId(10))));
  EXPECT_EQ(pending.count(TrackletId(20)), 2u);
}

TEST(PendingMeasurements, RenameToLandmarkWithNothingPending) {
  // to_id may already exist in the graph, with nothing pending this frame
  PendingMeasurements pending;
  pending.add(bg(FrameId(1), TrackletId(10)));

  EXPECT_TRUE(pending.renameLandmark(TrackletId(10), TrackletId(20)));
  EXPECT_THAT(pending.toVector(),
              UnorderedElementsAre(bg(FrameId(1), TrackletId(20))));
  EXPECT_EQ(pending.count(TrackletId(20)), 1u);
}

TEST(PendingMeasurements, RenameFromLandmarkWithNothingPending) {
  // a merge of landmarks with no pending measurements is accepted, no change
  PendingMeasurements pending;
  pending.add(bg(FrameId(1), TrackletId(20)));

  EXPECT_TRUE(pending.renameLandmark(TrackletId(10), TrackletId(20)));
  EXPECT_THAT(pending.toVector(),
              UnorderedElementsAre(bg(FrameId(1), TrackletId(20))));
}

TEST(PendingMeasurements, RenameRefusedWhenBothMeasuredAtOneFrame) {
  // same rule as Map::mergeLandmark; nothing may change
  PendingMeasurements pending;
  pending.add(bg(FrameId(1), TrackletId(10)));
  pending.add(bg(FrameId(2), TrackletId(10)));
  pending.add(bg(FrameId(2), TrackletId(20)));

  EXPECT_FALSE(pending.renameLandmark(TrackletId(10), TrackletId(20)));
  EXPECT_THAT(pending.toVector(),
              UnorderedElementsAre(bg(FrameId(1), TrackletId(10)),
                                   bg(FrameId(2), TrackletId(10)),
                                   bg(FrameId(2), TrackletId(20))));
  EXPECT_EQ(pending.count(TrackletId(10)), 2u);
  EXPECT_EQ(pending.count(TrackletId(20)), 1u);
}

TEST(PendingMeasurements, RenameRefusedOntoItself) {
  PendingMeasurements pending;
  pending.add(bg(FrameId(1), TrackletId(10)));
  EXPECT_FALSE(pending.renameLandmark(TrackletId(10), TrackletId(10)));
  EXPECT_THAT(pending.toVector(),
              UnorderedElementsAre(bg(FrameId(1), TrackletId(10))));
}

TEST(PendingMeasurements, ObjectMeasurements) {
  // a DoGraph's stager holds measurements of one object
  PendingMeasurements pending;
  pending.add(KeypointIdentifier(FrameId(1), TrackletId(10), ObjectId(3)));
  pending.add(KeypointIdentifier(FrameId(2), TrackletId(10), ObjectId(3)));
  EXPECT_TRUE(pending.renameLandmark(TrackletId(10), TrackletId(11)));
  EXPECT_THAT(pending.toVector(),
              UnorderedElementsAre(
                  KeypointIdentifier(FrameId(1), TrackletId(11), ObjectId(3)),
                  KeypointIdentifier(FrameId(2), TrackletId(11), ObjectId(3))));
  EXPECT_EQ(pending.removeLandmark(TrackletId(11)), 2u);
  EXPECT_TRUE(pending.empty());
}

TEST(PendingMeasurementsDeathTest, MixedObjectIdsAreRefused) {
  PendingMeasurements pending;
  pending.add(bg(FrameId(1), TrackletId(10)));
  EXPECT_DEATH(
      pending.add(KeypointIdentifier(FrameId(1), TrackletId(11), ObjectId(3))),
      "one object id");
}

TEST(PendingMeasurements, RandomOperationsMatchReferenceSet) {
  // random edits against a plain std::set as reference: the two indexes
  // must stay in step through any sequence of operations
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> op_dist(0, 9);
  std::uniform_int_distribution<dyno::FrameId::value_type> frame_dist(0, 7);
  std::uniform_int_distribution<dyno::TrackletId::value_type> tid_dist(0, 30);

  PendingMeasurements pending;
  std::set<KeypointIdentifier> reference;

  auto frames_of = [&reference](dyno::TrackletId tid) {
    std::set<dyno::FrameId> frames;
    for (const KeypointIdentifier& k : reference) {
      if (k.trackletId() == tid) frames.insert(k.frameId());
    }
    return frames;
  };

  for (int i = 0; i < 5000; i++) {
    const int op = op_dist(rng);
    if (op < 5) {
      // add (most common)
      const KeypointIdentifier kpi =
          bg(dyno::FrameId(frame_dist(rng)), dyno::TrackletId(tid_dist(rng)));
      EXPECT_EQ(pending.add(kpi), reference.insert(kpi).second);
    } else if (op < 8) {
      // remove one measurement
      const KeypointIdentifier kpi =
          bg(dyno::FrameId(frame_dist(rng)), dyno::TrackletId(tid_dist(rng)));
      EXPECT_EQ(pending.remove(kpi), reference.erase(kpi) > 0);
    } else if (op < 9) {
      // remove a landmark
      const dyno::TrackletId tid = dyno::TrackletId(tid_dist(rng));
      const size_t expected = frames_of(tid).size();
      for (const dyno::FrameId fid : frames_of(tid))
        reference.erase(bg(fid, tid));
      EXPECT_EQ(pending.removeLandmark(tid), expected);
    } else {
      // merge
      const dyno::TrackletId from = dyno::TrackletId(tid_dist(rng)),
                             to = dyno::TrackletId(tid_dist(rng));
      const std::set<dyno::FrameId> from_frames = frames_of(from);
      const std::set<dyno::FrameId> to_frames = frames_of(to);
      bool conflict = from == to;
      for (const dyno::FrameId fid : from_frames) {
        conflict |= to_frames.count(fid) > 0;
      }
      EXPECT_EQ(pending.renameLandmark(from, to), !conflict);
      if (!conflict) {
        for (const dyno::FrameId fid : from_frames) {
          reference.erase(bg(fid, from));
          reference.insert(bg(fid, to));
        }
      }
    }

    // both indexes agree with the reference
    ASSERT_EQ(pending.size(), reference.size()) << "after op " << i;
    for (dyno::TrackletId tid = TrackletId(0); tid <= 30; tid++) {
      ASSERT_EQ(pending.count(tid), frames_of(tid).size())
          << "landmark " << tid << " after op " << i;
    }
  }
  EXPECT_THAT(pending.toVector(), UnorderedElementsAreArray(reference));
}
