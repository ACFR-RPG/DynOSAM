#pragma once

#include <gtsam/geometry/Pose3.h>

#include <boost/container/small_vector.hpp>
#include <cstdint>
#include <vector>

#include "dynosam2/common/Types.hpp"
#include "dynosam_common/Types.hpp"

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

}  // namespace dyno2
