/*
 *   Copyright (c) 2023 ACFR-RPG, University of Sydney, Jesse Morris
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

#include <opencv4/opencv2/core.hpp>

#include "dynosam_common/Trajectories.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_core/GroundTruthPacket.hpp"

namespace dyno {

/**
 * @brief The result of an object detection from a detection network
 *
 */
struct ObjectDetection {
  //! Binary object mask of type CV_8U
  cv::Mat mask;
  cv::Rect bounding_box{};
  std::string class_name{"unknown"};
  float confidence{0.0};
};

struct TrackedObjectDetection : public ObjectDetection {
  //! Indicates the source of the result
  //! If detection it means inference (likely a NN was run on an imput image)
  //! If mask, it means some pre-processing was done and only a tracking mask
  //! was used to generate this detection result. In this case only the object
  //! id and bounding box should be used (ie. class_name and confidence will
  //! likely not be set)
  enum Source { DETECTION, MASK };

  ObjectId object_id{-1};
  bool well_tracked{false};
  Source source = Source::MASK;

  bool isValid() const {
    // This is implicitly checks that object_id is not -1 (ie not set)
    // AND is a valiid object label (i.e. is non-zero which is the background
    // label)
    return (object_id > background_label) && well_tracked;
  }
};

/**
 * @brief Holds object detection/tracking result
 *
 */
struct ObjectDetectionResult {
  std::vector<TrackedObjectDetection> detections;
  cv::Mat labelled_mask;
  cv::Mat input_image;  // Should be a 3 channel RGB image. Should always be set

  cv::Mat colouredMask() const;
  //! number of detections
  inline size_t num() const { return detections.size(); }
  ObjectIds objectIds() const;

  friend std::ostream& operator<<(std::ostream& os,
                                  const dyno::ObjectDetectionResult& res);
};

/**
 * @brief Calculate the local body velocity given the motion in world from k-1
 * to k and the object pose at k-1. This returns the body velocity at k-1
 * with first three elements representation angular velocity and last three
 * representing linear velocity
 *
 * @param H_W_km1_k const gtsam::Pose3&
 * @param L_W_km1 const gtsam::Pose3&
 * @param timestamp_k Timestamp
 * @param timestamp_km1 Timestamp
 * @return gtsam::Vector6
 */
gtsam::Vector6 calculateBodyMotion(const gtsam::Pose3& H_W_km1_k,
                                   const gtsam::Pose3& L_W_km1,
                                   Timestamp timestamp_k,
                                   Timestamp timestamp_km1);

}  // namespace dyno
