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

#include <type_traits>

#include "dynamic_slam_interfaces/msg/object_odometry.hpp"
#include "dynosam_common/Exceptions.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_sensors/CameraParams.hpp"
#include "image_transport/publisher.hpp"
#include "rcl_interfaces/msg/parameter.hpp"
#include "rclcpp/node.hpp"
#include "rclcpp/parameter.hpp"
#include "rclcpp/qos.hpp"
#include "rclcpp/time.hpp"
#include "rosidl_runtime_cpp/traits.hpp"

namespace dyno {

/**
 * @brief A generic type trait with the dyno namespace. Here we define compile
 * time conversions between c++ types and their corresponding
 * rcl_interfaces::msg::ParameterType. The following properies are defined:
 *
 * ::traits<double>::ros_parameter_type, where T=double is any primitive type
 * that has a parameter type versions, and,
 * ::traits<rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE>::cpp_type
 *
 *
 * @tparam T
 */
template <typename T>
struct traits;

namespace ros {

/**
 * @brief Initalises ROS, gflags and glog
 *
 * Returns a vector of non-ROS arguments
 *
 * @param argc
 * @param argv
 * @return std::vector<std::string>
 */
std::vector<std::string> initRosAndLogging(int argc, char *argv[]);

/**
 * @brief Initalises glog logging and auto discovers --flagfiles in the provided
 * params folder which will be added to the glog context.
 *
 * @param params_folder
 * @param executable_name
 */
void initGlog(const std::string &params_folder,
              const std::string &executable_name = "dynosam");

/**
 * @brief More sophisticated checks than just get_subscription_count.
 *
 * Code taken verbatum:
 * https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_visual_slam/blob/main/isaac_ros_visual_slam/include/isaac_ros_visual_slam/impl/has_subscribers.hpp
 *
 * @tparam T
 * @param publisher
 * @return true
 * @return false
 */
template <class T>
inline bool hasSubscribers(
    const std::shared_ptr<rclcpp::Publisher<T>> &publisher);

bool hasSubscribers(const image_transport::Publisher &publisher);

bool hasSubscribers(
    const std::shared_ptr<image_transport::Publisher> &publisher);

rclcpp::QoS addQosParameter(rclcpp::Node &node,
                            std::string default_qos = "SYSTEM_DEFAULT",
                            std::string parameter_name = "qos",
                            const int default_depth = 0,
                            const bool use_node_namespace = true);

rclcpp::QoS parseQosString(const std::string &str, const int depth = 0);

template <typename Msg, class Rep = int64_t, class Period = std::milli>
inline void waitAndGetMessage(
    Msg &msg, std::shared_ptr<rclcpp::Node> node, const std::string &topic,
    const std::chrono::duration<Rep, Period> &time_to_wait =
        std::chrono::duration<Rep, Period>(-1));

template <typename Adaptor, class Rep = int64_t, class Period = std::milli>
inline typename Adaptor::custom_type waitAndGetMessageViaAdaptor(
    std::shared_ptr<rclcpp::Node> node, const std::string &topic,
    const std::chrono::duration<Rep, Period> &time_to_wait =
        std::chrono::duration<Rep, Period>(-1));

/**
 * @brief Gets CameraParams from a sensor_msgs::msg::CameraInfo recieved on
 * the specified topic. This function is blocking until a message is recieved
 * (or until the time_to_wait) elapses.
 *
 * While this function returns a const ref to the CameraParams it also sets
 * the internal camera_params_. The camera params are then returned by the
 * overwritten getCameraParams, allowing the PipelineManager to access the
 * correct camera paramters.
 *
 * If waiting for more than 1 second the function will use ROS streaming
 * to log how long the function has waited for.
 *
 * @tparam Rep int64_t,
 * @tparam Period std::milli
 * @param topic const std::string&.
 * @param time_to_wait_topic const std::chrono::duration<Rep, Period>&. Time to
 * wait for camera params to arrive.
 * @return const CameraParams&
 */
template <class Rep = int64_t, class Period = std::milli>
inline CameraParams waitAndSetCameraParams(
    std::shared_ptr<rclcpp::Node> node, const std::string &topic,
    const std::chrono::duration<Rep, Period> &time_to_wait_topic =
        std::chrono::duration<Rep, Period>(-1));

/**
 * @brief Type trait to retrieve a c++ type from the corresponding
 * rcl_interfaces::msg::ParameterType.
 * dyno::ros::param_traits<rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE>::cpp_type
 * == decltype(double)
 *
 *
 * @tparam Type rcl_interfaces::msg::ParameterType
 */
template <uint8_t Type>
struct param_traits;

namespace internal {

// Taken from https://en.cppreference.com/w/cpp/types/type_identity
// since ROS2 does not support C++20 yet
template <class T>
struct type_identity {
  using type = T;
};

template <class T>
using type_identity_t = typename type_identity<T>::type;

template <typename Msg, typename = int>
struct HasMsgHeader : std::false_type {};

template <typename Msg>
struct HasMsgHeader<Msg, decltype((void)Msg::header, 0)> : std::true_type {};

template <typename Msg, typename = int>
struct HasChildFrame : std::false_type {};

template <typename Msg>
struct HasChildFrame<Msg, decltype((void)Msg::child_frame_id, 0)>
    : std::true_type {};

template <uint8_t Type>
struct RosParameterType {
  // as of the time of writing rcl_interfaces::msg::ParameterType:: is simply a
  // uint8 type for the sake of type safetly we will just check this as I dont
  // see version changes happening that much
  static_assert(std::is_same<decltype(Type), uint8_t>::value,
                "rcl_interfaces::msg::ParameterType:: is expected to be a "
                "uint8_t - check version!");
  static constexpr uint8_t ros_parameter_type = Type;
};

/**
 * @brief Type trait to retrieve a
 *
 * @tparam CPP_TYPE
 */
template <typename CPP_TYPE>
struct CppParameterType {
  using cpp_type = typename internal::type_identity_t<CPP_TYPE>;
};

}  // namespace internal

/**
 * @brief Exception thrown when a parameter is missing a default parameter and
 * MUST be set by the user at runtime (ie. no default value allowed)
 *
 */
class InvalidDefaultParameter : public DynosamException {
 public:
  InvalidDefaultParameter(const std::string &missing_param,
                          const std::string &custom_message = std::string())
      : DynosamException(
            "Missing required param " + missing_param +
            " which must set at runtime by the user (e.g. via a config file or "
            "via launch configurations)" +
            (custom_message.empty() ? "" : std::string(": " + custom_message))),
        missing_param_(missing_param),
        custom_message_(custom_message) {}

  const std::string &missingParam() const { return missing_param_; }
  const std::string &customMessage() const { return custom_message_; }

 private:
  const std::string missing_param_;
  const std::string custom_message_;
};

class Parameter {
 public:
  friend class Builder;

  /**
   * @brief Wrapper class to define paramter details. Using these details a
   * Parameter object can be created which declares the paramter with its
   * associated node automatically and can be used to directly access the latest
   * value.
   *
   */
  class Builder {
   public:
    /**
     * @brief Constructor with a node and param name. Default value is set to
     * type rclcpp::PARAMETER_NOT_SET and the resulting Parameter will throw an
     * 'InvalidDefaultParameter' exception upon construction unless the user
     * provides a default argument in the parameter overwrites.
     *
     * @param node
     * @param name
     */
    Builder(rclcpp::Node::SharedPtr node, const std::string &name);
    Builder(rclcpp::Node *node, const std::string &name);

    /**
     * @brief Construct with a node, param name and default type. The he value
     * type is determined by traits<ValueTypeT>::ros_parameter_type; and will be
     * used as the default value if a parameter overwrite is not provided
     *
     * @tparam ValueTypeT
     * @param node
     * @param name
     * @param value
     */
    template <typename ValueTypeT>
    Builder(rclcpp::Node::SharedPtr node, const std::string &name,
            ValueTypeT value);
    template <typename ValueTypeT>
    Builder(rclcpp::Node *node, const std::string &name, ValueTypeT value);

    /**
     * @brief Constructs a Parameter object from the details in this.
     *
     * As per the Parameter comments, upon constructio the parameter is
     * declared in the associated node (from this) and is kept in the
     * Parameter as a shared pointer.
     *
     * @return Parameter
     */
    Parameter finish() const;

    /**
     * @brief Updates the paramters description and a returns a reference to
     * this.
     *
     * Internally, updates parameter_descriptor_.
     *
     * @param description const std::string
     * @return Builder&
     */
    Builder &description(const std::string &description);

    /**
     * @brief Updates the read only flag and a returns a reference to this.
     *
     * Internally, updates parameter_descriptor_.
     *
     * @param read_only bool
     * @return Builder&
     */
    Builder &read_only(bool read_only);

    /**
     * @brief Updates the full internal paramter description and returns a
     * reference to this.
     *
     * @param parameter_description const
     * rcl_interfaces::msg::ParameterDescriptor
     * &
     * @return Builder&
     */
    Builder &parameter_description(
        const rcl_interfaces::msg::ParameterDescriptor &parameter_description);

    /**
     * @brief Name of the paramter
     *
     * @return const std::string&
     */
    inline const std::string &name() const { return parameter_.get_name(); }
    /**
     * @brief Casting operator and the internal storage for the parameter value
     *
     * @return rclcpp::ParameterValue
     */
    operator rclcpp::ParameterValue() const {
      return parameter_.get_parameter_value();
    }

    operator rcl_interfaces::msg::ParameterDescriptor() const {
      return parameter_descriptor_;
    }

   private:
    rclcpp::Node *node_;
    rclcpp::Parameter parameter_;
    rcl_interfaces::msg::ParameterDescriptor parameter_descriptor_;
  };

  /**
   * @brief Name of the paramter
   *
   * @return const std::string&
   */
  const std::string &name() const;

  /**
   * @brief Name of the associated node
   *
   * @return std::string
   */
  std::string node_name() const;

  /**
   * @brief Get the rclcpp::Parameter from the node
   *
   * @return rclcpp::Parameter
   */
  rclcpp::Parameter get() const;

  /**
   * @brief Get the c++ value from the node.
   *
   * rclcpp::exceptions::InvalidParameterTypeException	if the type doesn't
   * match
   *
   * @tparam ValueTypeT c++ type
   * @return decltype(auto)
   */
  template <typename ValueTypeT>
  decltype(auto) get() const;

  //   /**
  //    * @brief Registeres a calback to be triggered when a paramter is
  //    updated.
  //    *
  //    * This uses the /paramter_events and ParameterCallbackHandle mechanism
  //    internally.
  //    *
  //    * @tparam ValueTypeT
  //    * @param callback
  //    */
  //   template <typename ValueTypeT>
  //   void registerParamCallback(const std::function<void(ValueTypeT)>&
  //   callback);

  /**
   * @brief Get the c++ value from the node or the default value if param is not
   * set in the node. If the default value is used, the param in the node will
   * NOT be updated.
   *
   * This default value will only be used if there is NO value in the node, i.e
   * setting a default value from the Builder or using paramter
   * overwrites using NodeOptions or the launchfile will set value in the node
   * and the default_value argument will not be used.
   *
   * @tparam ValueTypeT
   * @param default_value
   * @return ValueTypeT
   */
  template <typename ValueTypeT>
  ValueTypeT get(ValueTypeT default_value) const;

  /**
   * @brief Specalisation for getting the value from the node as a std::string
   * or a default string.
   *
   * See template <typename ValueTypeT> ValueTypeT get(ValueTypeT) for details
   * on how the default value is used.
   *
   * @param default_value const char *
   * @return std::string
   */
  std::string get(const char *default_value) const;

  /**
   * @brief Specalisation for getting the value from the node as a std::string
   * or a default string.
   *
   * See template <typename ValueTypeT> ValueTypeT get(ValueTypeT) for details
   * on how the default value is used.
   *
   * @param default_value const std::string
   * @return std::string
   */
  std::string get(const std::string &default_value) const;

  inline bool isSet() const {
    return node_->get_parameter(this->name())
               .get_parameter_value()
               .get_type() != rclcpp::PARAMETER_NOT_SET;
  }

  /**
   * @brief Casting operator and returns the Paramter type from the node
   *
   * @return rclcpp::Parameter
   */
  operator rclcpp::Parameter() const { return this->get(); }

  /**
   * @brief Casting operator for the parameter value from the node
   *
   * @return rclcpp::ParameterValue
   */
  operator rclcpp::ParameterValue() const {
    return this->get().get_parameter_value();
  }

  operator std::string() const;

 private:
  Parameter(rclcpp::Node *node, const rclcpp::Parameter &parameter,
            const rcl_interfaces::msg::ParameterDescriptor &description);

  rclcpp::Parameter get_param(const rclcpp::Parameter &default_param) const;

  void declare();

  template <typename ValueTypeT>
  decltype(auto) get_param(const rclcpp::Parameter &default_param) const;

 private:
  mutable rclcpp::Node *node_;
  const rclcpp::Parameter
      default_parameter_;  //! the original parameter, prior to declaration with
                           //! the node, as provided by Builder
  const rcl_interfaces::msg::ParameterDescriptor description_;

  //   mutable std::shared_ptr<rclcpp::ParameterEventHandler> param_subscriber_;
  //   //! monitors paramter changes mutable
  //   std::shared_ptr<rclcpp::ParameterCallbackHandle> cb_handle_; //! Callback
  //   handler - must remain in scope for the callbacks to remain

  //   mutable PropertyHandler property_handler_; //! Handler for param specific
  //   callbacks
};

/**
 * @brief Convert ROS time to Timestamp (exact: both are integer nanoseconds)
 *
 * @param time
 * @return Timestamp
 */
Timestamp fromRosTime(const rclcpp::Time &time);

/**
 * @brief Converts Timestamp to ROS time (exact: both are integer nanoseconds)
 *
 * @param timestamp
 * @return rclcpp::Time
 */
rclcpp::Time toRosTime(Timestamp timestamp);

/**
 * @brief Where a ROS message keeps its header and child frame id.
 *
 * The default finds top-level `header` / `child_frame_id` members (e.g.
 * nav_msgs::msg::Odometry has both, geometry_msgs::msg::PoseStamped only a
 * header). Specialise it for a message that keeps them elsewhere, e.g. nested
 * in a field, so that convertWithHeader can stamp it.
 *
 * The accessors are only instantiated behind `if constexpr (has_...)`, so a
 * message without those members still compiles.
 *
 * @tparam Msg ROS message type
 */
template <typename Msg>
struct MsgFrameAccess {
  static constexpr bool has_header = internal::HasMsgHeader<Msg>::value;
  static constexpr bool has_child_frame = internal::HasChildFrame<Msg>::value;
  static auto &header(Msg &msg) { return msg.header; }
  static auto &childFrame(Msg &msg) { return msg.child_frame_id; }
};

/**
 * @brief dynamic_slam_interfaces ObjectOdometry has no header of its own: its
 * stamp and frames are those of the nested odom (see the message definition).
 */
template <>
struct MsgFrameAccess<dynamic_slam_interfaces::msg::ObjectOdometry> {
  using Msg = dynamic_slam_interfaces::msg::ObjectOdometry;
  static constexpr bool has_header = true;
  static constexpr bool has_child_frame = true;
  static auto &header(Msg &msg) { return msg.odom.header; }
  static auto &childFrame(Msg &msg) { return msg.odom.child_frame_id; }
};

/**
 * @brief Converts from input type to output type where output type is a ROS
 * message, then sets its header and child frame id.
 *
 * Uses dyno::convert<INPUT, OUTPUT> for the content. Then, if the message has
 * a header (MsgFrameAccess<OUTPUT>::has_header) sets its stamp and frame id,
 * and if it has a child frame id and child_frame_id is given, sets it.
 *
 * @param input value to convert
 * @param output [out] ROS message
 * @param timestamp header stamp
 * @param frame_id header frame id
 * @param child_frame_id child frame id, if the message has one
 * @return false if dyno::convert failed
 */
template <typename INPUT, typename OUTPUT,
          typename = std::enable_if_t<
              rosidl_generator_traits::is_message<OUTPUT>::value>>
bool convertWithHeader(
    const INPUT &input, OUTPUT &output, Timestamp timestamp,
    const std::string &frame_id,
    std::optional<std::string> child_frame_id = std::nullopt) {
  if (!dyno::convert<INPUT, OUTPUT>(input, output)) return false;

  using Access = MsgFrameAccess<OUTPUT>;
  // stamp the header, wherever the message keeps it
  if constexpr (Access::has_header) {
    Access::header(output).stamp = toRosTime(timestamp);
    Access::header(output).frame_id = frame_id;
  }

  // set the child frame id, if the message has one and it is given
  if constexpr (Access::has_child_frame) {
    if (child_frame_id) {
      Access::childFrame(output) = child_frame_id.value();
    }
  }

  return true;
}

}  // namespace ros
}  // namespace dyno

#define DECLARE_ROS_PARAM_TYPE_CONVERSIONS(CPP_TYPE, PARAMETER_TYPE) \
  template <>                                                        \
  struct dyno::traits<CPP_TYPE>                                      \
      : dyno::ros::internal::RosParameterType<PARAMETER_TYPE> {};    \
  template <>                                                        \
  struct dyno::ros::param_traits<PARAMETER_TYPE>                     \
      : dyno::ros::internal::CppParameterType<CPP_TYPE> {};

DECLARE_ROS_PARAM_TYPE_CONVERSIONS(
    bool, rcl_interfaces::msg::ParameterType::PARAMETER_BOOL)
DECLARE_ROS_PARAM_TYPE_CONVERSIONS(
    int, rcl_interfaces::msg::ParameterType::PARAMETER_INTEGER)
DECLARE_ROS_PARAM_TYPE_CONVERSIONS(
    double, rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE)
DECLARE_ROS_PARAM_TYPE_CONVERSIONS(
    const char *, rcl_interfaces::msg::ParameterType::PARAMETER_STRING)
DECLARE_ROS_PARAM_TYPE_CONVERSIONS(
    std::vector<bool>, rcl_interfaces::msg::ParameterType::PARAMETER_BOOL_ARRAY)
DECLARE_ROS_PARAM_TYPE_CONVERSIONS(
    std::vector<int>,
    rcl_interfaces::msg::ParameterType::PARAMETER_INTEGER_ARRAY)
DECLARE_ROS_PARAM_TYPE_CONVERSIONS(
    std::vector<double>,
    rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE_ARRAY)
DECLARE_ROS_PARAM_TYPE_CONVERSIONS(
    std::vector<const char *>,
    rcl_interfaces::msg::ParameterType::PARAMETER_STRING_ARRAY)

// specalise for the non-specific rclcpp::ParameterValue type (which is a c++
// object type) as rcl_interfaces::msg::ParameterType::PARAMETER_NOT_SET when a
// Paramter is not set we can only retrieve its ParameterValue and not cast it
// to a type since it does not know which type it is!
template <>
struct dyno::traits<rclcpp::ParameterValue>
    : dyno::ros::internal::RosParameterType<
          rcl_interfaces::msg::ParameterType::PARAMETER_NOT_SET> {};

template <>
struct dyno::traits<std::string>
    : dyno::ros::internal::RosParameterType<
          rcl_interfaces::msg::ParameterType::PARAMETER_STRING> {};

#include "dynosam_ros_common/RosUtils-impl.hpp"
