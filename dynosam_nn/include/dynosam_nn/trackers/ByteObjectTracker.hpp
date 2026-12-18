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

#pragma once

#include "dynosam_nn/trackers/ObjectTracker.hpp"
#include "dynosam_nn/trackers/byte_tracker/ByteTracker.hpp"

namespace dyno {

/**
 * @brief 2D (image space) multi-object tracker using ByteTrack: Kalman filter
 * on the bounding box and IoU association, in two stages (high then low
 * confidence detections).
 *
 */
class ByteObjectTracker : public ObjectTracker {
 public:
  DYNO_POINTER_TYPEDEFS(ByteObjectTracker)

  // keep the base's track(detections, prior) visible (it ignores the prior)
  using ObjectTracker::track;

  std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections) override;

 private:
  ::byte_track::ByteTracker impl_tracker_;
};

}  // namespace dyno
