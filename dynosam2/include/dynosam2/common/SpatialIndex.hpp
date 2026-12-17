#pragma once

#include <gtsam/geometry/Point2.h>
#include <gtsam/geometry/Pose3.h>

#include <boost/container/small_vector.hpp>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "dynosam2/common/Types.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_common/anms/anms/nanoflann.hpp"

/**
 * Spatial indices used by dynosam2:
 *  - KeyframeSpatialIndex (estimator): keyframes by camera position in W, for
 *    the historical support views of map matching;
 *  - KeypointSpatialIndex (frontend): keypoints by image position (pixels),
 *    for radius searches when matching against projected landmarks.
 */

namespace dyno2 {

/**
 * @brief Keyframes indexed by camera position (world frame W), to find the
 * keyframes near a camera pose in constant time whatever the trajectory length.
 *
 * A sparse voxel hash: the voxel size equals the query radius, so a query
 * visits only the 27 voxels around the query position. Each keyframe stores
 * its camera centre t_W and optical axis z_W (the camera z axis in W); both
 * follow the keyframe's pose through update(), which only moves a keyframe
 * between voxels when its voxel changes.
 */
class KeyframeSpatialIndex {
 public:
  struct Hit {
    dyno::FrameId keyframe_id;
    //! distance (m) between the camera centres
    double distance;
  };

  //! voxel_size (m): the largest query radius
  explicit KeyframeSpatialIndex(double voxel_size);

  void insert(dyno::FrameId keyframe_id, const gtsam::Pose3& X_W);
  //! no-op for a frame that is not indexed
  void update(dyno::FrameId keyframe_id, const gtsam::Pose3& X_W);
  bool contains(dyno::FrameId keyframe_id) const;
  size_t size() const { return entries_.size(); }
  double voxelSize() const { return voxel_size_; }

  /**
   * @brief Keyframes whose camera centre is within radius of X_W's and whose
   * optical axis is within max_angle of X_W's (z_kf . z >= cos_max_angle).
   * Clears hits first; radius must not exceed the voxel size.
   */
  void query(const gtsam::Pose3& X_W, double radius, double cos_max_angle,
             std::vector<Hit>& hits) const;

 private:
  struct Entry {
    dyno::FrameId keyframe_id;
    gtsam::Point3 t_W;
    gtsam::Point3 z_W;
    uint64_t voxel;
  };
  using VoxelEntries = boost::container::small_vector<uint32_t, 4>;

  //! voxel coordinates (floor(t / voxel_size) per axis) packed into one key
  static uint64_t packVoxel(int64_t x, int64_t y, int64_t z);
  void voxelCoordinates(const gtsam::Point3& t_W, int64_t& x, int64_t& y,
                        int64_t& z) const;
  uint64_t voxelKey(const gtsam::Point3& t_W) const;
  void removeFromVoxel(uint64_t voxel, uint32_t entry_index);

  const double voxel_size_;
  std::vector<Entry> entries_;
  UnorderedFlatMap<dyno::FrameId, uint32_t> entry_of_keyframe_;
  UnorderedFlatMap<uint64_t, VoxelEntries> voxels_;
};

/**
 * @brief nanoflann dataset adaptor over 2D keypoint locations (pixels).
 *
 * Owns a copy of the points. nanoflann accesses the data through the
 * kdtree_get_point_count / kdtree_get_pt / kdtree_get_bbox interface, and the
 * point index it returns is the index into the vector given here.
 */
class KeypointCloud {
 public:
  explicit KeypointCloud(gtsam::Point2Vector points)
      : points_(std::move(points)) {}

  std::size_t kdtree_get_point_count() const { return points_.size(); }

  double kdtree_get_pt(const std::size_t index,
                       const std::size_t dimension) const {
    return dimension == 0 ? points_[index].x() : points_[index].y();
  }

  //! squared L2 distance between query_point and point index
  double kdtree_distance(const double* query_point, const std::size_t index,
                         std::size_t size) const;

  //! no precomputed bounding box: nanoflann computes it
  template <class BoundingBox>
  bool kdtree_get_bbox(BoundingBox&) const {
    return false;
  }

  const gtsam::Point2& operator[](std::size_t index) const {
    return points_[index];
  }

 private:
  gtsam::Point2Vector points_;
};

//! static 2D kd-tree (L2) over a KeypointCloud
using KeypointKDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, KeypointCloud>, KeypointCloud, 2,
    std::size_t>;

/**
 * @brief Keypoints of one image indexed by pixel location, for fixed-radius
 * neighbour queries.
 *
 * The kd-tree is built once in the constructor over a copy of the points and
 * is not updated afterwards: build a new index for a new set of keypoints.
 * Results are indices into the vector given to the constructor.
 */
class KeypointSpatialIndex {
 public:
  explicit KeypointSpatialIndex(const gtsam::Point2Vector& points);

  //! indices of the keypoints within radius (pixels) of query, unordered
  std::vector<std::size_t> radiusSearch(const gtsam::Point2& query,
                                        double radius) const;

  std::size_t size() const { return cloud_.kdtree_get_point_count(); }

 private:
  KeypointCloud cloud_;
  KeypointKDTree tree_;  //! references cloud_, so declared after it
};

}  // namespace dyno2
