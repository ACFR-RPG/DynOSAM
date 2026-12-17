/*
 *   Copyright (c) 2026 ACFR-RPG, University of Sydney, Jesse Morris
 (jesse.morris@sydney.edu.au)
 *   All rights reserved.

 *   Permission is hereby granted, free of charge, to any person obtaining a
 copy
 *   of this software and associated documentation files (the "Software"), to
 deal
 *   in the Software without restriction, including without limitation the
 rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:

 *   The above copyright notice and this permission notice shall be included in
 all
 *   copies or substantial portions of the Software.

 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 THE
 *   SOFTWARE.
 */

#pragma once

#include <optional>
#include <ostream>
#include <string>
#include <unordered_map>

#include "dynosam/common/Types.hpp"
#include "dynosam_common/Trajectories.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_core/DynamicObjects.hpp"
#include "dynosam_core/GroundTruthPacket.hpp"

// DynoSAM 1 object pose propagation (moved from dynosam_core)

namespace dyno {

// TODO: eventually this should be the same as from the object-track module!
// right now detected by frontend
enum class ObjectTrackingStatus {
  New = 0,
  WellTracked = 1,
  PoorlyTracked = 2,
  ReTracked = 3,
  Lost = 4
};

using ObjectTrackingStatusMap = gtsam::FastMap<ObjectId, ObjectTrackingStatus>;

std::ostream& operator<<(std::ostream& os,
                         const dyno::ObjectTrackingStatus& status);

template <>
inline std::string to_string(const ObjectTrackingStatus& status) {
  static const std::unordered_map<ObjectTrackingStatus, std::string> map = {
      {ObjectTrackingStatus::New, "New"},
      {ObjectTrackingStatus::WellTracked, "WellTracked"},
      {ObjectTrackingStatus::PoorlyTracked, "PoorlyTracked"},
      {ObjectTrackingStatus::ReTracked, "ReTracked"},
      {ObjectTrackingStatus::Lost, "Lost"}};
  return map.at(status);
}

enum PropogateType {
  InitGT,
  InitCentroid,
  Propogate,    // Propogated via a motion
  Interpolate,  // Interpolated via a motion
  Reinit        // Reinitalisaed via a centroid
};

using PropogatePoseResult = TemporalObjectCentricMap<PropogateType>;

/**
 * @brief Propogated a map of object poses via their motions or otherwise.
 *
 * At its core, take a map of object poses and a current frame, as well as a map
 * of estimation motions, H, at the current frame and propogates the object
 * poses according to: ^wH_k = ^w_{k-1}H_K * ^wL_{k-1} which is then added to
 * the object_poses.
 *
 * If ^wL_{k-1} is not available in the ObjectPoseMap but  ^w_{k-1}H_K is in the
 * MotionEstimateMap then EITHER object_centroids_k_1 is used as the translation
 * component of ^wL_{k-1} or the ground truth is - if GroundTruthPacketMap is
 * provided, then initalisation with ground truth is preferred.
 *
 * If ^wL_{k-1} and ^w_{k-1}H_K is not available the function will attempt to
 * interpolate between the the last object pose available in the map and the
 * current pose (initalised with object_centroids_k). If the last object pose is
 * too far away, the function will just re-enit with the current centroid.
 *
 * @param object_trajectories
 * @param object_motions_k
 * @param object_centroids_k_1
 * @param object_centroids_k
 * @param frame_id_k
 * @param timestamp_k
 * @param timestamp_km1
 * @param gt_packet_map std::optional<GroundTruthPacketMap> optionally provided
 * @param result PropogatePoseResult* result map. If not null, will be populated
 * with how each object new object pose was calculated
 */
void propogateObjectTrajectory(
    MultiObjectTrajectories& object_trajectories,
    const MotionEstimateMap& object_motions_k,
    const gtsam::Point3Vector& object_centroids_k_1,
    const gtsam::Point3Vector& object_centroids_k, FrameId frame_id_k,
    Timestamp timestamp_k, Timestamp timestamp_km1,
    std::optional<GroundTruthPacketMap> gt_packet_map = {},
    PropogatePoseResult* result = nullptr);

}  // namespace dyno
