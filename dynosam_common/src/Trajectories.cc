#include "dynosam_common/Trajectories.hpp"

namespace dyno {

void MultiObjectTrajectories::insert(ObjectId object_id, FrameId frame_id,
                                     Timestamp timestamp,
                                     const PoseWithMotion& data) {
  if (!hasObject(object_id)) {
    this->insert2(object_id, PoseWithMotionTrajectory{});
  }

  this->at(object_id).insert(frame_id, timestamp, data);
}

bool MultiObjectTrajectories::hasObject(ObjectId object_id) const {
  return this->exists(object_id);
}
size_t MultiObjectTrajectories::numObjects() const { return this->size(); }
ObjectIds MultiObjectTrajectories::objectIds() const {
  ObjectIds object_ids;
  std::transform(this->begin(), this->end(), std::back_inserter(object_ids),
                 [](auto entry) { return entry.first; });
  return object_ids;
}

bool MultiObjectTrajectories::hasFrame(ObjectId object_id,
                                       FrameId frame_id) const {
  if (!hasObject(object_id)) {
    return false;
  }

  const auto& trajectory = this->at(object_id);
  return trajectory.exists(frame_id);
}

FrameId MultiObjectTrajectories::lastFrame() const {
  FrameId frame_id;
  Timestamp timestamp;
  CHECK(getTemporalLastEntry(frame_id, timestamp));
  (void)timestamp;

  return frame_id;
}

Timestamp MultiObjectTrajectories::lastTimestamp() const {
  FrameId frame_id;
  Timestamp timestamp;
  CHECK(getTemporalLastEntry(frame_id, timestamp));
  (void)frame_id;

  return timestamp;
}

MultiObjectTrajectories::EntryMap MultiObjectTrajectories::entriesAtFrame(
    FrameId frame_id) const {
  EntryMap entry_map;
  for (const auto& [object_id, trajectory] : *this) {
    if (this->hasFrame(object_id, frame_id)) {
      const auto& trajectory = this->at(object_id);
      entry_map.insert2(object_id, trajectory.get(frame_id));
    }
  }
  return entry_map;
}

MultiObjectTrajectories MultiObjectTrajectories::trajectoriesAtFrame(
    FrameId frame_id) const {
  MultiObjectTrajectories trajectories;
  for (const auto& [object_id, trajectory] : *this) {
    if (this->hasFrame(object_id, frame_id)) {
      const auto& trajectory = this->at(object_id);
      trajectories.insert2(object_id, trajectory);
    }
  }
  return trajectories;
}

bool MultiObjectTrajectories::getTemporalLastEntry(FrameId& frame_id,
                                                   Timestamp& timestamp) const {
  if (this->empty()) {
    return false;
  }

  auto max_it = std::max_element(
      this->begin(), this->end(), [](const auto& a, const auto& b) {
        return a.second.maxFrame() < b.second.maxFrame();
      });

  if (max_it != this->end()) {
    frame_id = max_it->second.maxFrame();
    timestamp = max_it->second.endTime();
    return true;
  }
  return false;
}

}  // namespace dyno
