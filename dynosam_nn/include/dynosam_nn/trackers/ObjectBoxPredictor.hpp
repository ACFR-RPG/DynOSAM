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

#include <gtsam/geometry/Pose3.h>

#include <map>
#include <memory>
#include <opencv4/opencv2/core.hpp>
#include <optional>

#include "dynosam_common/Types.hpp"
#include "dynosam_common/utils/Macros.hpp"
#include "dynosam_nn/trackers/ObjectTrackingPrior.hpp"
#include "dynosam_sensors/Camera.hpp"

namespace dyno {

/**
 * @brief Predicts an object's pose at a later time with a constant body
 * velocity: L_W(t_k) = L_W * Exp(twist_L * (t_k - t)).
 *
 * Duplicates dyno2::predictPoseBodyVelocity (dynosam2 frontend/Utils.hpp),
 * which dynosam_nn cannot depend on; to be moved to a shared place if kept.
 *
 * @param object last estimate of the object (pose, twist, time)
 * @param timestamp time to predict to (not before the estimate)
 * @return gtsam::Pose3 predicted object pose in W
 */
gtsam::Pose3 predictObjectPose(const ObjectTrackingPrior::Object& object,
                               Timestamp timestamp);

/**
 * @brief Projects an object's landmarks into an image.
 *
 * @param camera camera model (OpenCV camera convention)
 * @param X_W camera pose in W
 * @param L_W object pose in W
 * @param m_L landmarks in the object frame L
 * @return std::map<size_t, Keypoint> pixel of each landmark that is in front of
 * the camera and inside the image, keyed by its index in m_L
 */
std::map<size_t, Keypoint> projectLandmarks(const Camera& camera,
                                            const gtsam::Pose3& X_W,
                                            const gtsam::Pose3& L_W,
                                            const gtsam::Point3Vector& m_L);

/**
 * @brief Predicts where a tracked object's box will be in image k from its
 * estimated state.
 *
 * Returns nothing when it cannot (e.g. too few landmarks in view); the tracker
 * then associates with its own box.
 */
class ObjectBoxPredictor {
 public:
  DYNO_POINTER_TYPEDEFS(ObjectBoxPredictor)

  virtual ~ObjectBoxPredictor() = default;

  /**
   * @brief Predicted box of the object in image k.
   *
   * @param prior frame k: its time and the predicted camera pose X_W_k
   * @param object last estimate of the object
   * @param track_box the track's box in the image of that estimate, if known
   * @return std::optional<cv::Rect2f> predicted box in image k
   */
  virtual std::optional<cv::Rect2f> predict(
      const ObjectTrackingPrior& prior,
      const ObjectTrackingPrior::Object& object,
      const std::optional<cv::Rect2f>& track_box) const = 0;
};

/**
 * @brief (a) The box around the object's landmarks projected into image k.
 *
 * Sparse landmarks give a box smaller than the object's detected extent.
 */
class ProjectedLandmarksBoxPredictor : public ObjectBoxPredictor {
 public:
  /**
   * @param camera camera model
   * @param min_points fewest landmarks in view to predict a box
   */
  ProjectedLandmarksBoxPredictor(Camera::Ptr camera, size_t min_points = 5);

  std::optional<cv::Rect2f> predict(
      const ObjectTrackingPrior& prior,
      const ObjectTrackingPrior::Object& object,
      const std::optional<cv::Rect2f>& track_box) const override;

 private:
  Camera::Ptr camera_;
  size_t min_points_;
};

/**
 * @brief (b) The track's box moved by the object's projected motion.
 *
 * The landmarks visible both at the last estimate (L_W, X_W) and at k
 * (predicted L_W_k, X_W_k) are projected at both times; the box is shifted by
 * the change of their median pixel position and scaled about its centre by the
 * change of their spread (median absolute deviation). The box keeps the
 * detected extent; the estimate supplies the motion, including depth changes.
 */
class MotionShiftedBoxPredictor : public ObjectBoxPredictor {
 public:
  /**
   * @param camera camera model
   * @param min_points fewest landmarks visible at both times to predict a box
   */
  MotionShiftedBoxPredictor(Camera::Ptr camera, size_t min_points = 5);

  /**
   * @return std::optional<cv::Rect2f> nothing without a track box
   */
  std::optional<cv::Rect2f> predict(
      const ObjectTrackingPrior& prior,
      const ObjectTrackingPrior::Object& object,
      const std::optional<cv::Rect2f>& track_box) const override;

 private:
  Camera::Ptr camera_;
  size_t min_points_;
};

}  // namespace dyno
