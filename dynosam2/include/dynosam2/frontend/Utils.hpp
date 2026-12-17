#pragma once

#include <pcl/point_types.h>

#include <opencv4/opencv2/opencv.hpp>

#include "dynosam_common/Types.hpp"
#include "dynosam_sensors/CameraParams.hpp"

namespace dyno2 {

/// @param dt_stamp time from T_WB_prev to T_WB_curr (seconds taken here)
inline Velocity3 computeWorldVelocity(const gtsam::Pose3& T_WB_prev,
                                      const gtsam::Pose3& T_WB_curr,
                                      dyno::Timestamp dt_stamp) {
  if (!dt_stamp.isPositive()) {
    throw std::invalid_argument("dt must be positive");
  }
  const double dt = dt_stamp.seconds();

  // Linear velocity in the world frame.
  const Eigen::Vector3d linear =
      (T_WB_curr.translation() - T_WB_prev.translation()) / dt;

  // Relative rotation.
  const gtsam::Rot3 R_delta =
      T_WB_prev.rotation().between(T_WB_curr.rotation());

  // Rotation vector: axis multiplied by angle.
  const Eigen::Vector3d angular = gtsam::Rot3::Logmap(R_delta) / dt;

  // return linear and angular velocities in the world frame
  return {linear, T_WB_prev.rotation().rotate(angular)};
}

/// @param dt_stamp prediction horizon (seconds taken here)
inline gtsam::Pose3 predictPoseConstantVelocity(const gtsam::Pose3& pose,
                                                const Velocity3& velocity_W,
                                                dyno::Timestamp dt_stamp) {
  if (dt_stamp.isNegative()) {
    throw std::invalid_argument("Prediction horizon must be non-negative");
  }
  const double dt = dt_stamp.seconds();

  // Constant world-frame linear velocity.
  const Eigen::Vector3d predicted_translation =
      pose.translation() + velocity_W.linear * dt;

  // Constant world-frame angular velocity.
  const Eigen::Vector3d rotation_vector = velocity_W.angular * dt;
  const gtsam::Rot3 delta_rotation = gtsam::Rot3::Expmap(rotation_vector);

  // Left-compose because angular velocity is expressed in the world frame.
  const gtsam::Rot3 predicted_rotation =
      delta_rotation.compose(pose.rotation());

  return gtsam::Pose3(predicted_rotation, predicted_translation);
}

/**
 * @brief Body velocity: the constant SE(3) twist that takes T_WB_prev to
 * T_WB_curr.
 *
 * T_WB_curr = T_WB_prev * Exp(twist * dt), with
 * twist = [angular; linear] = Log(T_WB_prev^-1 * T_WB_curr) / dt (gtsam's
 * Pose3 Logmap order). Unlike computeWorldVelocity (rotation and translation
 * extrapolated separately), a constant twist moves the body along a screw
 * (e.g. an arc for a turning car). Pair it with predictPoseBodyVelocity, which
 * uses the same Exp, so a constant motion is reproduced exactly.
 *
 * @param T_WB_prev body pose in W at the earlier time
 * @param T_WB_curr body pose in W at the later time
 * @param dt_stamp time from T_WB_prev to T_WB_curr (must be positive)
 * @return Velocity3 angular [rad/s] and linear [m/s] velocity, both in the
 * body frame B
 */
inline Velocity3 computeBodyVelocity(const gtsam::Pose3& T_WB_prev,
                                     const gtsam::Pose3& T_WB_curr,
                                     dyno::Timestamp dt_stamp) {
  if (!dt_stamp.isPositive()) {
    throw std::invalid_argument("dt must be positive");
  }
  const double dt = dt_stamp.seconds();

  // motion of the body expressed in its own (previous) frame
  const gtsam::Pose3 T_prev_curr = T_WB_prev.between(T_WB_curr);
  const gtsam::Vector6 twist = gtsam::Pose3::Logmap(T_prev_curr) / dt;
  return Velocity3{twist.tail<3>(), twist.head<3>()};
}

/**
 * @brief Predicts a pose with a constant body velocity:
 * T_WB(t + dt) = T_WB(t) * Exp(twist * dt).
 *
 * @param T_WB body pose in W at time t
 * @param velocity_B body velocity (from computeBodyVelocity), in the body
 * frame B
 * @param dt_stamp prediction horizon (must be non-negative)
 * @return gtsam::Pose3 predicted body pose in W at t + dt
 */
inline gtsam::Pose3 predictPoseBodyVelocity(const gtsam::Pose3& T_WB,
                                            const Velocity3& velocity_B,
                                            dyno::Timestamp dt_stamp) {
  if (dt_stamp.isNegative()) {
    throw std::invalid_argument("Prediction horizon must be non-negative");
  }
  const double dt = dt_stamp.seconds();
  return T_WB * gtsam::Pose3::Expmap(velocity_B.twist() * dt);
}

inline void logPoseValidity(const std::string& name, const gtsam::Pose3& pose,
                            const double tol = 1e-6) {
  const Eigen::Matrix3d R = pose.rotation().matrix();

  const double orthogonality_error =
      (R.transpose() * R - Eigen::Matrix3d::Identity()).norm();

  const double determinant = R.determinant();

  LOG(INFO) << name << "\nR:\n"
            << R << "\nt: " << pose.translation().transpose()
            << "\northogonality error: " << orthogonality_error
            << "\ndeterminant: " << determinant;
  (void)(tol);
  // CHECK_LT(orthogonality_error, tol);
  // CHECK_NEAR(determinant, 1.0, tol);
}

/**
 * @brief Checks whether a keypoint lies within image bounds and, optionally,
 *        belongs to a specified object according to an object mask.
 */
struct BoundsChecker {
  const int cols;
  const int rows;
  const cv::Mat object_mask;

  BoundsChecker(int c, int r) : cols(c), rows(r), object_mask() {}

  BoundsChecker(int c, int r, const cv::Mat mask)
      : cols(c), rows(r), object_mask(mask) {
    if (cols != object_mask.cols || rows != object_mask.rows) {
      throw dyno::DynosamException(
          "BoundsChecker construction failed: object mask has inconsistent "
          "dimensions!");
    }
  }

  explicit BoundsChecker(const cv::Mat& mask)
      : cols(mask.cols), rows(mask.rows), object_mask(mask) {}

  inline bool operator()(const cv::Point2f& point) const {
    const int x = cvRound(point.x);
    const int y = cvRound(point.y);

    return x >= 0 && x < cols && y >= 0 && y < rows;
  }

  inline bool operator()(const cv::Point2f& point,
                         dyno::ObjectId expected_id) const {
    const int x = cvRound(point.x);
    const int y = cvRound(point.y);

    if (x < 0 || x >= cols || y < 0 || y >= rows) {
      return false;
    }

    // Without an object mask, only the image bounds can be checked.
    if (object_mask.empty()) {
      return true;
    }

    return object_mask.at<dyno::ObjectId>(y, x) == expected_id;
  }

  inline bool operator()(const dyno::Keypoint& point) const {
    return (*this)(utils::gtsamPointToCv<float>(point));
  }

  inline bool operator()(const dyno::Keypoint& point,
                         dyno::ObjectId expected_id) const {
    return (*this)(utils::gtsamPointToCv<float>(point), expected_id);
  }
};

/* @brief Super fast implementation of K^{-1} * kp, returning normalized bearing
 * vector. Basic benchmarking shows at least a 7x speed up over the raw eigen
 * version: (K_inv * gtsam::Vector3(kp(0), kp(1), 1.0)).normzlied().
 *
 * Implementation takes advantage of the structure of the K matrix.
 *
 * @param fx
 * @param fy
 * @param cx
 * @param cy
 * @param kp
 * @return gtsam::Vector3
 */
inline gtsam::Vector3 bearingOptimized(double fx, double fy, double cx,
                                       double cy, const gtsam::Point2& kp) {
  const double nx = (kp.x() - cx) / fx;
  const double ny = (kp.y() - cy) / fy;

  const double inv_norm = 1.0 / std::sqrt(nx * nx + ny * ny + 1.0);

  return gtsam::Vector3(nx * inv_norm, ny * inv_norm, inv_norm);
}

struct ComputeBearing {
  const double fx_, fy_, cx_, cy_;

  ComputeBearing(const dyno::CameraParams& params)
      : fx_(params.fx()),
        fy_(params.fy()),
        cx_(params.cu()),
        cy_(params.cv()) {}

  inline gtsam::Vector3 operator()(const gtsam::Point2& kp) const {
    return bearingOptimized(fx_, fy_, cx_, cy_, kp);
  }
};

}  // namespace dyno2
