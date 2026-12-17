#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "dynosam2/common/SpatialIndex.hpp"

using dyno::FrameId;

using namespace dyno2;
using ::testing::UnorderedElementsAre;

namespace {

// camera looking along W's z axis (identity rotation) at t
gtsam::Pose3 cameraAt(double x, double y, double z) {
  return gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(x, y, z));
}

std::vector<dyno::FrameId> queryIds(const KeyframeSpatialIndex& index,
                                    const gtsam::Pose3& X_W, double radius,
                                    double cos_max_angle = -1.0) {
  std::vector<KeyframeSpatialIndex::Hit> hits;
  index.query(X_W, radius, cos_max_angle, hits);
  std::vector<dyno::FrameId> ids;
  for (const auto& hit : hits) ids.push_back(hit.keyframe_id);
  return ids;
}

}  // namespace

TEST(KeyframeSpatialIndex, FindsKeyframesWithinRadius) {
  KeyframeSpatialIndex index(5.0);
  index.insert(FrameId(1), cameraAt(0, 0, 0));
  index.insert(FrameId(2), cameraAt(3, 0, 0));
  index.insert(FrameId(3), cameraAt(4.9, 0, 0));
  index.insert(FrameId(4), cameraAt(5.1, 0, 0));
  index.insert(FrameId(5), cameraAt(0, 20, 0));
  EXPECT_EQ(index.size(), 5u);

  EXPECT_THAT(queryIds(index, cameraAt(0, 0, 0), 5.0),
              UnorderedElementsAre(1, 2, 3));
  EXPECT_THAT(queryIds(index, cameraAt(0, 0, 0), 3.5),
              UnorderedElementsAre(1, 2));
}

TEST(KeyframeSpatialIndex, ReportsDistances) {
  KeyframeSpatialIndex index(5.0);
  index.insert(FrameId(1), cameraAt(3, 4, 0));
  std::vector<KeyframeSpatialIndex::Hit> hits;
  index.query(cameraAt(0, 0, 0), 5.0, -1.0, hits);
  ASSERT_EQ(hits.size(), 1u);
  EXPECT_NEAR(hits[0].distance, 5.0, 1e-9);
}

TEST(KeyframeSpatialIndex, FiltersByViewingDirection) {
  KeyframeSpatialIndex index(5.0);
  // same place: looking the same way, 30 deg off, 90 deg off, backwards
  index.insert(FrameId(1), cameraAt(1, 0, 0));
  index.insert(FrameId(2), gtsam::Pose3(gtsam::Rot3::Ry(30.0 * M_PI / 180.0),
                                        gtsam::Point3(1, 0, 0)));
  index.insert(FrameId(3), gtsam::Pose3(gtsam::Rot3::Ry(M_PI / 2.0),
                                        gtsam::Point3(1, 0, 0)));
  index.insert(FrameId(4),
               gtsam::Pose3(gtsam::Rot3::Ry(M_PI), gtsam::Point3(1, 0, 0)));

  const double cos45 = std::cos(45.0 * M_PI / 180.0);
  EXPECT_THAT(queryIds(index, cameraAt(0, 0, 0), 5.0, cos45),
              UnorderedElementsAre(1, 2));
  EXPECT_THAT(queryIds(index, cameraAt(0, 0, 0), 5.0, -1.0),
              UnorderedElementsAre(1, 2, 3, 4));
}

TEST(KeyframeSpatialIndex, CrossesVoxelBoundariesAndNegativeCoordinates) {
  KeyframeSpatialIndex index(5.0);
  // around the origin, where floor() changes sign on every axis
  index.insert(FrameId(1), cameraAt(-0.1, -0.1, -0.1));
  index.insert(FrameId(2), cameraAt(0.1, 0.1, 0.1));
  index.insert(FrameId(3), cameraAt(-4.0, 2.0, -1.0));
  index.insert(FrameId(4), cameraAt(-12.0, 0.0, 0.0));

  EXPECT_THAT(queryIds(index, cameraAt(0, 0, 0), 5.0),
              UnorderedElementsAre(1, 2, 3));
  EXPECT_THAT(queryIds(index, cameraAt(-10.0, 0, 0), 5.0),
              UnorderedElementsAre(4));
}

TEST(KeyframeSpatialIndex, UpdateMovesKeyframesBetweenVoxels) {
  KeyframeSpatialIndex index(5.0);
  index.insert(FrameId(1), cameraAt(0, 0, 0));
  index.insert(FrameId(2), cameraAt(1, 0, 0));

  // a correction within the voxel, then one into a far voxel
  index.update(FrameId(1), cameraAt(0.5, 0, 0));
  EXPECT_THAT(queryIds(index, cameraAt(0, 0, 0), 5.0),
              UnorderedElementsAre(1, 2));
  index.update(FrameId(1), cameraAt(100, 0, 0));
  EXPECT_THAT(queryIds(index, cameraAt(0, 0, 0), 5.0), UnorderedElementsAre(2));
  EXPECT_THAT(queryIds(index, cameraAt(100, 0, 0), 5.0),
              UnorderedElementsAre(1));
  EXPECT_EQ(index.size(), 2u);

  // re-inserting updates instead of duplicating; unknown ids are ignored
  index.insert(FrameId(1), cameraAt(0, 0, 0));
  index.update(FrameId(99), cameraAt(0, 0, 0));
  EXPECT_EQ(index.size(), 2u);
  EXPECT_FALSE(index.contains(FrameId(99)));
  EXPECT_THAT(queryIds(index, cameraAt(0, 0, 0), 5.0),
              UnorderedElementsAre(1, 2));
}

TEST(KeyframeSpatialIndex, MatchesBruteForceOnRandomTrajectory) {
  // many keyframes, many moved; the 27-voxel query must agree with checking
  // every keyframe
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> position(-50.0, 50.0);
  std::uniform_real_distribution<double> angle(-M_PI, M_PI);
  const double radius = 4.0, cos_max_angle = std::cos(M_PI / 3.0);

  KeyframeSpatialIndex index(radius);
  std::vector<gtsam::Pose3> poses;
  const auto randomPose = [&]() {
    return gtsam::Pose3(
        gtsam::Rot3::Ypr(angle(rng), angle(rng), angle(rng)),
        gtsam::Point3(position(rng), position(rng), position(rng) / 10.0));
  };
  for (dyno::FrameId k = FrameId(0); k < 2000; k++) {
    poses.push_back(randomPose());
    index.insert(k, poses.back());
  }
  for (dyno::FrameId k = FrameId(0); k < 2000; k += 3) {
    poses[static_cast<size_t>(k)] = randomPose();
    index.update(k, poses[static_cast<size_t>(k)]);
  }

  for (int q = 0; q < 200; q++) {
    const gtsam::Pose3 X_W = randomPose();
    std::vector<dyno::FrameId> expected;
    const gtsam::Point3 z_W = X_W.rotation().matrix().col(2);
    for (dyno::FrameId k = FrameId(0); k < poses.size(); k++) {
      const gtsam::Point3 z_kf =
          poses[static_cast<size_t>(k)].rotation().matrix().col(2);
      if ((poses[static_cast<size_t>(k)].translation() - X_W.translation())
                  .norm() <= radius &&
          z_kf.dot(z_W) >= cos_max_angle) {
        expected.push_back(k);
      }
    }
    std::vector<dyno::FrameId> found =
        queryIds(index, X_W, radius, cos_max_angle);
    std::sort(found.begin(), found.end());
    EXPECT_EQ(found, expected);
  }
}
