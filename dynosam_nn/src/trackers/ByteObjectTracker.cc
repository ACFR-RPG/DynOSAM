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

#include "dynosam_nn/trackers/ByteObjectTracker.hpp"

namespace dyno {

template <typename T>
cv::Rect fromByeTrackRect(const byte_track::Rect<T>& rect) {
  return cv::Rect(static_cast<int>(rect.x()), static_cast<int>(rect.y()),
                  static_cast<int>(rect.width()),
                  static_cast<int>(rect.height()));
}

// ByteTracker keeps lost tracks frame_rate / 30 * track_buffer frames
ByteObjectTracker::ByteObjectTracker(size_t max_frames_lost)
    : impl_tracker_(30, static_cast<int>(max_frames_lost)) {}

std::vector<TrackedObjectDetection> ByteObjectTracker::track(
    const std::vector<ObjectDetection>& detections) {
  return toTrackedDetections(impl_tracker_.update(detections));
}

std::vector<TrackedObjectDetection> ByteObjectTracker::toTrackedDetections(
    const std::vector<byte_track::STrackPtr>& object_tracks) {
  std::vector<TrackedObjectDetection> output;
  output.reserve(object_tracks.size());
  for (size_t i = 0; i < object_tracks.size(); i++) {
    const auto& object_track = object_tracks.at(i);

    TrackedObjectDetection single_result;
    single_result.bounding_box = fromByeTrackRect(object_track->getRect());
    single_result.mask = object_track->getMask();
    single_result.class_name = object_track->getClassName();
    single_result.confidence = object_track->getScore();
    single_result.object_id = static_cast<ObjectId>(object_track->getTrackId());
    //   //is this the only indicater we should be using!?
    single_result.well_tracked = object_track->isActivated();

    output.push_back(single_result);
  }

  return output;
}

}  // namespace dyno
