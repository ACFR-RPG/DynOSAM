#include "dynosam2/common/SpatialIndex.hpp"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>

namespace dyno2 {

namespace {
// 21 bits per axis: +-2^20 voxels (+-5000 km at 5 m voxels)
constexpr int kBitsPerAxis = 21;
constexpr uint64_t kAxisMask = (uint64_t{1} << kBitsPerAxis) - 1;

gtsam::Point3 opticalAxis(const gtsam::Pose3& X_W) {
  return X_W.rotation().matrix().col(2);
}
}  // namespace

KeyframeSpatialIndex::KeyframeSpatialIndex(double voxel_size)
    : voxel_size_(voxel_size) {
  CHECK_GT(voxel_size_, 0.0);
}

uint64_t KeyframeSpatialIndex::packVoxel(int64_t x, int64_t y, int64_t z) {
  // two's complement, truncated to 21 bits per axis
  return (static_cast<uint64_t>(x) & kAxisMask) |
         ((static_cast<uint64_t>(y) & kAxisMask) << kBitsPerAxis) |
         ((static_cast<uint64_t>(z) & kAxisMask) << (2 * kBitsPerAxis));
}

void KeyframeSpatialIndex::voxelCoordinates(const gtsam::Point3& t_W,
                                            int64_t& x, int64_t& y,
                                            int64_t& z) const {
  x = static_cast<int64_t>(std::floor(t_W.x() / voxel_size_));
  y = static_cast<int64_t>(std::floor(t_W.y() / voxel_size_));
  z = static_cast<int64_t>(std::floor(t_W.z() / voxel_size_));
}

uint64_t KeyframeSpatialIndex::voxelKey(const gtsam::Point3& t_W) const {
  int64_t x, y, z;
  voxelCoordinates(t_W, x, y, z);
  return packVoxel(x, y, z);
}

void KeyframeSpatialIndex::insert(dyno::FrameId keyframe_id,
                                  const gtsam::Pose3& X_W) {
  if (contains(keyframe_id)) {
    update(keyframe_id, X_W);
    return;
  }
  const uint32_t entry_index = static_cast<uint32_t>(entries_.size());
  const uint64_t voxel = voxelKey(X_W.translation());
  entries_.push_back(
      Entry{keyframe_id, X_W.translation(), opticalAxis(X_W), voxel});
  entry_of_keyframe_.emplace(keyframe_id, entry_index);
  voxels_[voxel].push_back(entry_index);
}

void KeyframeSpatialIndex::update(dyno::FrameId keyframe_id,
                                  const gtsam::Pose3& X_W) {
  const auto it = entry_of_keyframe_.find(keyframe_id);
  if (it == entry_of_keyframe_.end()) {
    return;
  }
  Entry& entry = entries_[it->second];
  entry.t_W = X_W.translation();
  entry.z_W = opticalAxis(X_W);
  // move between voxels only when the voxel changed (the usual case is a
  // small correction inside the same voxel)
  const uint64_t voxel = voxelKey(entry.t_W);
  if (voxel != entry.voxel) {
    removeFromVoxel(entry.voxel, it->second);
    voxels_[voxel].push_back(it->second);
    entry.voxel = voxel;
  }
}

bool KeyframeSpatialIndex::contains(dyno::FrameId keyframe_id) const {
  return entry_of_keyframe_.find(keyframe_id) != entry_of_keyframe_.end();
}

void KeyframeSpatialIndex::removeFromVoxel(uint64_t voxel,
                                           uint32_t entry_index) {
  const auto it = voxels_.find(voxel);
  CHECK(it != voxels_.end());
  VoxelEntries& voxel_entries = it->second;
  const auto entry_it =
      std::find(voxel_entries.begin(), voxel_entries.end(), entry_index);
  CHECK(entry_it != voxel_entries.end());
  // order within a voxel does not matter
  *entry_it = voxel_entries.back();
  voxel_entries.pop_back();
  if (voxel_entries.empty()) {
    voxels_.erase(it);
  }
}

void KeyframeSpatialIndex::query(const gtsam::Pose3& X_W, double radius,
                                 double cos_max_angle,
                                 std::vector<Hit>& hits) const {
  CHECK_LE(radius, voxel_size_)
      << "Query radius larger than the voxel size: the 27-voxel search would "
         "miss keyframes";
  hits.clear();
  const gtsam::Point3 t_W = X_W.translation();
  const gtsam::Point3 z_W = opticalAxis(X_W);
  const double radius_squared = radius * radius;

  // the 27 voxels around t_W contain every point within one voxel size
  int64_t cx, cy, cz;
  voxelCoordinates(t_W, cx, cy, cz);
  for (int64_t dx = -1; dx <= 1; dx++) {
    for (int64_t dy = -1; dy <= 1; dy++) {
      for (int64_t dz = -1; dz <= 1; dz++) {
        const auto it = voxels_.find(packVoxel(cx + dx, cy + dy, cz + dz));
        if (it == voxels_.end()) {
          continue;
        }
        for (const uint32_t entry_index : it->second) {
          const Entry& entry = entries_[entry_index];
          const double distance_squared = (entry.t_W - t_W).squaredNorm();
          if (distance_squared > radius_squared ||
              entry.z_W.dot(z_W) < cos_max_angle) {
            continue;
          }
          hits.push_back(Hit{entry.keyframe_id, std::sqrt(distance_squared)});
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// KeypointSpatialIndex
// ----------------------------------------------------------------------------

double KeypointCloud::kdtree_distance(const double* query_point,
                                      const std::size_t index,
                                      std::size_t size) const {
  double distance = 0.0;
  for (std::size_t i = 0; i < size; ++i) {
    const double diff = query_point[i] - points_[index](i);
    distance += diff * diff;
  }
  return distance;
}

KeypointSpatialIndex::KeypointSpatialIndex(const gtsam::Point2Vector& points)
    : cloud_(points),
      tree_(2, cloud_, nanoflann::KDTreeSingleIndexAdaptorParams(10)) {
  tree_.buildIndex();
}

std::vector<std::size_t> KeypointSpatialIndex::radiusSearch(
    const gtsam::Point2& query, double radius) const {
  const double query_point[2] = {query.x(), query.y()};

  // nanoflann works with squared L2 distances
  std::vector<std::pair<std::size_t, double>> results;
  nanoflann::SearchParams search_params;
  tree_.radiusSearch(query_point, radius * radius, results, search_params);

  // keep the indices only
  std::vector<std::size_t> indices;
  indices.reserve(results.size());
  for (const auto& result : results) indices.push_back(result.first);
  return indices;
}

}  // namespace dyno2
