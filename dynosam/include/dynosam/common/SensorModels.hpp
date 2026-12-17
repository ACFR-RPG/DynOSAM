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

#include "dynosam_common/SensorModels.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_opt/Map.hpp"

// DynoSAM 1 only sensor models (moved from dynosam_common)

namespace dyno {

/// @brief A landmark (3D point) estimate/measurement with covariance
struct LandmarkStatus : public GenericValueTrackWithCov<Landmark> {
  using Base = GenericValueTrackWithCov<Landmark>;
  using Base::Base;

  // Alias for MeasurementWithCovariance<Landmark>
  using Base::Value;

  static LandmarkStatus Static(const Value& lmk, FrameId frame_id,
                               Timestamp timestamp, TrackletId tracklet_id,
                               ReferenceFrame reference_frame);

  static LandmarkStatus StaticInLocal(const Value& lmk, FrameId frame_id,
                                      Timestamp timestamp,
                                      TrackletId tracklet_id);

  static LandmarkStatus StaticInGlobal(const Value& lmk, FrameId frame_id,
                                       Timestamp timestamp,
                                       TrackletId tracklet_id);

  static LandmarkStatus Dynamic(const Value& lmk, FrameId frame_id,
                                Timestamp timestamp, TrackletId tracklet_id,
                                ObjectId object_id,
                                ReferenceFrame reference_frame);

  static LandmarkStatus DynamicInLocal(const Value& lmk, FrameId frame_id,
                                       Timestamp timestamp,
                                       TrackletId tracklet_id,
                                       ObjectId object_id);

  static LandmarkStatus DynamicInGlobal(const Value& lmk, FrameId frame_id,
                                        Timestamp timestamp,
                                        TrackletId tracklet_id,
                                        ObjectId object_id);
};

/// @brief A vector of LandmarkStatus
typedef GenericTrackedStatusVector<LandmarkStatus> StatusLandmarkVector;

template <typename M>
struct measurement_traits {};

/// @brief (gtsam) Point3 with covariance
typedef MeasurementWithCovariance<gtsam::Point3> Point3Measurement;

/**
 * @brief Structure to contain all possible visual measurements from a camera
 * setup including monocular, RGBD and stereo measurements with covariance
 * matrices
 *
 */
class CameraMeasurement {
 public:
  // CameraMeasurement() = default;
  CameraMeasurement(const MeasurementWithCovariance<Keypoint>& keypoint);

  CameraMeasurement& keypoint(
      const MeasurementWithCovariance<Keypoint>& keypoint);
  CameraMeasurement& landmark(
      const MeasurementWithCovariance<Landmark>& landmark);
  CameraMeasurement& depth(const MeasurementWithCovariance<Depth>& depth);
  CameraMeasurement& rightKeypoint(
      const MeasurementWithCovariance<Keypoint>& right_keypoint);

  bool monocular() const;
  bool rgbd() const;
  bool stereo() const;

  bool hasLandmark() const;

  const MeasurementWithCovariance<Keypoint>& keypoint() const;
  const MeasurementWithCovariance<Landmark>& landmark() const;
  const MeasurementWithCovariance<Depth>& depth() const;
  const MeasurementWithCovariance<Keypoint>& rightKeypoint() const;

  StereoMeasurement::Optional stereoMeasurement() const;

 protected:
  //! 2D keypoint measurement with covariance.
  //! If the measurement is stereo, then this is expected to be the left
  //! keypoint.
  MeasurementWithCovariance<Keypoint> keypoint_;
  //! 3d Landmark measurement in the camera frame with covariance
  MeasurementWithCovariance<Landmark>::Optional landmark_ = {};
  //! Depth measurement associated with an RGBD camera. Usually used to project
  //! a 2D keypoint into a 3D landmark. There should never be a case where we
  //! have depth without a landmark
  MeasurementWithCovariance<Depth>::Optional depth_ = {};
  //! Right 2D keypoint measurement with covariance (associated with the right
  //! frame of a stereo pair).
  MeasurementWithCovariance<Keypoint>::Optional right_keypoint_ = {};
};

using CameraMeasurementStatus = GenericValueTrack<CameraMeasurement>;
/// @brief A vector of CameraMeasurementStatus
typedef GenericTrackedStatusVector<CameraMeasurementStatus>
    CameraMeasurementStatusVector;

// TODO: streamline this strucure SHould return an option if not exists and
// just return the masurement itsself!!
template <>
struct measurement_traits<CameraMeasurement> {
  // static constexpr bool has_point = true;
  // static constexpr bool has_keypoint = true;

  static Landmark point(const CameraMeasurement& measurement) {
    return measurement.landmark();
  }

  static std::pair<Landmark, gtsam::SharedNoiseModel> pointWithCovariance(
      const CameraMeasurement& measurement) {
    return {measurement.landmark().measurement(),
            measurement.landmark().model()};
  }

  static Keypoint keypoint(const CameraMeasurement& measurement) {
    return measurement.keypoint();
  }

  static std::pair<Keypoint, gtsam::SharedNoiseModel> keypointWithCovariance(
      const CameraMeasurement& measurement) {
    return {measurement.keypoint().measurement(),
            measurement.keypoint().model()};
  }

  static Keypoint rightKeypoint(const CameraMeasurement& measurement) {
    return measurement.rightKeypoint();
  }

  static std::pair<Keypoint, gtsam::SharedNoiseModel>
  rightKeypointWithCovariance(const CameraMeasurement& measurement) {
    return {measurement.rightKeypoint().measurement(),
            measurement.rightKeypoint().model()};
  }

  static StereoMeasurement::Optional stereo(
      const CameraMeasurement& measurement) {
    return measurement.stereoMeasurement();
  }
};

using MapVision = RegularMap<CameraMeasurement>;
using ObjectNodeV = MapVision::ObjectNodeT;
using LandmarkNodeV = MapVision::LandmarkNodeT;
using FrameNodeV = MapVision::FrameNodeT;

}  // namespace dyno
