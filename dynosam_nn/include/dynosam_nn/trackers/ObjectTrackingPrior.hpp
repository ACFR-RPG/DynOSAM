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

#include <unordered_map>
#include <vector>

#include "dynosam_common/Types.hpp"

namespace dyno {

/**
 * @brief Estimated object states given to an object tracker for image k, so it
 * can predict where each tracked object appears.
 *
 * Poses share one world frame W; the camera pose uses the OpenCV camera
 * convention (z forward), as the projection expects.
 */
struct ObjectTrackingPrior {
  /**
   * @brief Last estimate of one object.
   */
  struct Object {
    //! last estimated object pose in W
    gtsam::Pose3 L_W{};
    //! time of that estimate
    Timestamp timestamp{};
    //! camera pose in W at the time of that estimate
    gtsam::Pose3 X_W{};
    //! body velocity at that estimate: twist [angular; linear] (rad/s, m/s) in
    //! the object frame L, so L_W(t + dt) = L_W * Exp(twist_L * dt)
    gtsam::Vector6 twist_L{gtsam::Vector6::Zero()};
    //! landmarks in the object frame L
    std::vector<gtsam::Point3> m_L{};
  };

  //! image k
  FrameId frame_id{};
  //! time of image k
  Timestamp timestamp{};
  //! predicted camera pose in W at k
  gtsam::Pose3 X_W_k{};
  //! objects with an estimate, keyed by object (= track) id
  std::unordered_map<ObjectId, Object> objects{};
};

}  // namespace dyno
