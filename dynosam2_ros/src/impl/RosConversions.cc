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
