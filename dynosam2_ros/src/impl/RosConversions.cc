#include "dynamic_slam_interfaces/msg/object_odometry.hpp"
#include "dynosam2/common/Types.hpp"
#include "nav_msgs/msg/odometry.hpp"

/**
 * @brief Convert a PoseVelocity3 to a nav_msgs::msg::Odometry.
 * We expect all properties of PoseVelocity3 to be represented in the nav (i.e.
 * world) frame. Following the requirements of nav_msgs::msg::Odometry we
 * convert the velocities into the body frame.
 *
 * @tparam
 * @param pose_v const PoseVelocity3&
 * @param msg nav_msgs::msg::Odometry&
 * @return true
 * @return false
 */
template <>
bool dyno::convert(const dyno2::PoseVelocity3& pose_v,
                   nav_msgs::msg::Odometry& msg) {
  const gtsam::Pose3& X_W = pose_v.pose;
  dyno::convert(X_W, msg);

  const gtsam::Vector6 twist = pose_v.bodyVelocity().twist();
  dyno::convert(twist, msg.twist.twist);
  return true;
}

/**
 * @brief Converts an ObjectOdometry into the ObjectOdometry ROS message.
 *
 *
 * @param odometry object odometry
 * @param msg [out] dynamic_slam_interfaces::msg::ObjectOdometry
 * @return true
 */
template <>
bool dyno::convert(const dyno2::ObjectOdometry& odometry,
                   dynamic_slam_interfaces::msg::ObjectOdometry& msg) {
  // object pose and body velocity (nav_msgs/Odometry: twist in the child
  // frame, i.e. the object's body frame)
  dyno::convert(odometry.L_W_k, msg.odom);
  dyno::convert(odometry.velocity_L.twist(), msg.odom.twist.twist);

  // motion in the world from the object's previous state to k
  dyno::convert(odometry.H_W_km1_k.estimate(), msg.h_w_km1_k.pose);

  msg.object_id = static_cast<decltype(msg.object_id)>(odometry.object_id);
  // unused (left over from DynoSAM 1; to be removed from the message)
  msg.sequence = 0;
  return true;
}
