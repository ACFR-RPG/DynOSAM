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

#include "dynosam_common/Types.hpp"
#include "dynosam_processing/DatasetReader.hpp"
#include "dynosam_sensors/VIFrontendInput.hpp"

namespace dyno {

// rgb, depth, motion mask (may be empty), gt
using Usyd4dProvider = DatasetReader<cv::Mat, cv::Mat, GroundTruthInputPacket>;

/**
 * @brief Reads a USYD-4D sequence exported by usyd4d_data_private
 * (ros2bag_calibrated.py --export):
 *
 *   rgb/<stamp_ns>.png, depth/<stamp_ns>.png (uint16 mm), mask/<stamp_ns>.png
 *   (optional), camera_pose.csv, object_pose.csv, imu.csv, calibration.yaml.
 *
 * Images are already undistorted (zero distortion in calibration.yaml).
 * Poses are in the raw Vicon world V; the reader aligns them so the camera
 * pose at the first processed frame (--starting_frame) is the identity
 * (W = that camera frame, OpenCV convention).
 * If mask/ has no image for a frame, no mask is given and the pipeline's own
 * object detection is used.
 */
class Usyd4dLoader : public Usyd4dProvider {
 public:
  Usyd4dLoader(const fs::path& dataset_path);

  CanonicalSensorRig::Ptr sensorRig() const override { return sensor_rig_; }

 private:
  BasicDynoSensorRig::Ptr sensor_rig_;
};

}  // namespace dyno
