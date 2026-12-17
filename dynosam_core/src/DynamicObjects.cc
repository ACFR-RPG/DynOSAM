/*
 *   Copyright (c) 2024 ACFR-RPG, University of Sydney, Jesse Morris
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

#include "dynosam_core/DynamicObjects.hpp"

#include "dynosam_core/GroundTruthPacket.hpp"
#include "dynosam_cv/CvUtils.hpp"

namespace dyno {

cv::Mat ObjectDetectionResult::colouredMask() const {
  // input image should never be empty
  if (num() == 0 || labelled_mask.empty()) {
    return input_image;
  }
  return utils::labelMaskToRGB(labelled_mask,
                               static_cast<int>(background_label), input_image);
}

ObjectIds ObjectDetectionResult::objectIds() const {
  ObjectIds object_ids;
  std::transform(
      detections.begin(), detections.end(), std::back_inserter(object_ids),
      [](const TrackedObjectDetection& result) { return result.object_id; });
  return object_ids;
}

std::ostream& operator<<(std::ostream& os,
                         const dyno::ObjectDetectionResult& res) {
  os << "ObjectDetectionResult:\n";
  os << "  detections (" << res.detections.size() << "):\n";
  for (const auto& det : res.detections) {
    os << "    object id=" << det.object_id << ", class=" << det.class_name
       << ", confidence=" << det.confidence << ", bbox=(" << det.bounding_box.x
       << "," << det.bounding_box.y << "," << det.bounding_box.width << ","
       << det.bounding_box.height << ")\n";
  }
  // if (!res.labelled_mask.empty()) {
  //     os << "  labelled_mask: (" << res.labelled_mask.rows
  //        << "x" << res.labelled_mask.cols
  //        << ", channels=" << res.labelled_mask.channels() << ")\n";
  // } else {
  //     os << "  labelled_mask: empty\n";
  // }
  return os;
}

gtsam::Vector6 calculateBodyMotion(const gtsam::Pose3& H_W_km1_k,
                                   const gtsam::Pose3& L_W_km1,
                                   Timestamp timestamp_k,
                                   Timestamp timestamp_km1) {
  const double dt = (timestamp_k - timestamp_km1).seconds();
  if (dt <= 1e-6) {
    LOG(WARNING) << "Bad timestamp detected! Return zero velocity!";
    return gtsam::Vector6::Zero();
  }

  // Compose to get the new pose
  gtsam::Pose3 L_W_k = H_W_km1_k * L_W_km1;

  // Relative motion in the LOCAL (body) frame
  gtsam::Pose3 L_km1_H_L_k = L_W_km1.between(L_W_k);

  // Use GTSAM Logmap to get twist (ω, v)
  gtsam::Vector6 xi = gtsam::Pose3::Logmap(L_km1_H_L_k);

  // Convert to velocity
  return xi / dt;
}

}  // namespace dyno
