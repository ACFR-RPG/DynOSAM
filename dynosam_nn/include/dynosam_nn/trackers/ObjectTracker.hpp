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

#include <vector>

#include "dynosam_common/Types.hpp"
#include "dynosam_core/DynamicObjects.hpp"
#include "dynosam_nn/trackers/ObjectTrackingPrior.hpp"

namespace dyno {

/**
 * @brief Base class for a multi-object tracker.
 *
 * Associates the untracked detections of each new image with existing tracks
 * and assigns temporally consistent object ids. Must be called once per image,
 * in temporal order, including images with no detections.
 *
 */
class ObjectTracker {
 public:
  DYNO_POINTER_TYPEDEFS(ObjectTracker)

  virtual ~ObjectTracker() = default;
  virtual std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections) = 0;

  /**
   * @brief Tracks the detections of the next image, given estimated object
   * states that the tracker may use to predict its tracks.
   *
   * Default: the prior is ignored (track(detections)).
   *
   * @param detections untracked detections of image k
   * @param prior estimated object states for image k
   * @return std::vector<TrackedObjectDetection>
   */
  virtual std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections,
      const ObjectTrackingPrior& prior) {
    (void)prior;
    return track(detections);
  }

  /**
   * @brief Tracks with a prior and a depth image registered to the detections'
   * image (to measure each detection's depth).
   *
   * Default: the depth is ignored (track(detections, prior)).
   *
   * @param detections untracked detections of image k
   * @param prior estimated object states for image k
   * @param depth depth [m] per pixel (CV_64F); empty when not available
   * @return std::vector<TrackedObjectDetection>
   */
  virtual std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections,
      const ObjectTrackingPrior& prior, const cv::Mat& depth) {
    (void)depth;
    return track(detections, prior);
  }

  /**
   * @brief Tracks with a prior, a depth image and the image the detections
   * were made on (e.g. to track points between images).
   *
   * Default: the image is ignored (track(detections, prior, depth)).
   *
   * @param detections untracked detections of image k
   * @param prior estimated object states for image k
   * @param depth depth [m] per pixel (CV_64F); empty when not available
   * @param rgb image k (BGR, 8-bit)
   * @return std::vector<TrackedObjectDetection>
   */
  virtual std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections,
      const ObjectTrackingPrior& prior, const cv::Mat& depth,
      const cv::Mat& rgb) {
    (void)rgb;
    return track(detections, prior, depth);
  }

  /**
   * @brief Writes debugging output for the image last passed to track.
   *
   * Default: nothing.
   *
   * @param rgb the image whose detections were last tracked
   */
  virtual void writeDebugOutput(const cv::Mat& rgb) { (void)rgb; }
};

}  // namespace dyno
