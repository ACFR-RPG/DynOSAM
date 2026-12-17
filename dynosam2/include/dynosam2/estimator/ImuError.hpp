#pragma once

#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/NavState.h>

#include "dynosam2/common/Types.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_sensors/ImuFrontend.hpp"
#include "dynosam_sensors/ImuMeasurements.hpp"

namespace dyno2 {

/**
 * @brief A wrapper around a Printegration IMU measurement containing extra
 * information, the PIM itself, and the raw measurements, for the interval
 * k0 -> k1 (possibly merged over several frames, see append).
 *
 * This is NOT a relative pose: the preintegrated position delta excludes
 * gravity and the initial velocity, so a relative pose T_k0_k1 can only be
 * obtained by predicting from a full state (predict). Use the PIM directly
 * for IMU factors.
 *
 * Loosly inspired by okvis::ceres::ImuError
 *
 */
class ImuError {
 public:
  typedef gtsam::imuBias::ConstantBias Bias;
  ImuError(const dyno::ImuMeasurements& measurements,
           dyno::CombinedPIMParamPtr params, dyno::FrameId k0, dyno::FrameId k1,
           const Bias& bias = {});

  DYNO_POINTER_TYPEDEFS(ImuError)

  inline dyno::FrameId from() const { return k0(); }
  inline dyno::FrameId to() const { return k1(); }

  /// @brief The starting (from) frame.
  /// @return
  inline dyno::FrameId k0() const { return imu_measurements_.from(); }
  /// @brief The ending (to) frame.
  /// @return
  inline dyno::FrameId k1() const { return imu_measurements_.to(); }

  /// @brief The starting timestamp.
  /// @return
  inline dyno::Timestamp t0() const {
    return imu_measurements_.estimate().timestamps_(0);
  }

  /// @brief The ending timestamp.
  /// @return
  inline dyno::Timestamp t1() const {
    return imu_measurements_.estimate().timestamps_(Eigen::last);
  }

  inline const gtsam::PreintegratedCombinedMeasurements& getPim() const {
    return pim_;
  }

  void append(const ImuError& error);

  /// @brief Append with the same bias terms
  /// @param measurements
  void append(const dyno::ImuMeasurements& measurements, dyno::FrameId k1);

  gtsam::NavState predict(const gtsam::NavState& nav_state_k0,
                          const Bias& bias) const;

 private:
  bool mergeMeasurements(const dyno::ImuMeasurements& z1);

 private:
  struct HeavyImuMeasurements
      : public dyno::HeavyReferenceFrameValue<dyno::ImuMeasurements> {
    typedef dyno::HeavyReferenceFrameValue<dyno::ImuMeasurements> Base;
    using Base::Base;
    void setTo(dyno::FrameId fid) { to_ = fid; }
  };

  HeavyImuMeasurements imu_measurements_;
  //! Preintegrated measurements
  gtsam::PreintegratedCombinedMeasurements pim_;
};

/**
 * @brief Relative pose T_ij (frame j expressed in frame i) with its covariance
 * (tangent space of T_ij, [rotation, translation]), between frames i = from()
 * and j = to().
 *
 */
class RelativePoseError {
 public:
  DYNO_POINTER_TYPEDEFS(RelativePoseError)

  RelativePoseError(const dyno::Pose3Measurement& T_ij, dyno::FrameId from,
                    dyno::FrameId to);

  inline dyno::FrameId from() const { return impl_.from(); }
  inline dyno::FrameId to() const { return impl_.to(); }

  /// @brief Relative pose measurement from i to j in i
  gtsam::Pose3 deltaXij() const;
  /// @brief Relative uncertainty from i to j in i
  gtsam::Matrix66 covariance() const;
  /// @brief The relative pose as a Pose3Measurement with bundled uncertainty
  dyno::Pose3Measurement asMeasurement() const;

 private:
  HeavyPose3Measurement impl_;
};

}  // namespace dyno2
