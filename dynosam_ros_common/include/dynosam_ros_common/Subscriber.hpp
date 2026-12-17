#pragma once

#include <dynosam_processing/DataReader.hpp>
#include <mutex>

#if __has_include(<cv_bridge/cv_bridge.hpp>)  // requires GCC >= 5
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>  // ros2 changed to .hpp some point...
#endif

#include "dynosam_ros_common/CameraSystem.hpp"
#include "dynosam_ros_common/adaptors/GroundtuthPacketAdaptor.hpp"
#include "dynosam_ros_common/adaptors/ImuMeasurementAdaptor.hpp"
#include "dynosam_ros_common/diagnostics/SensorDiagnostics.hpp"
#include "image_transport/image_transport.hpp"
#include "rclcpp/node.hpp"
#include "rclcpp/node_options.hpp"
#include "sensor_msgs/image_encodings.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/imu.hpp"

namespace dyno {

/// @brief Alias to a sensor_msgs::msg::Image::ConstSharedPtr using the
/// definitions in image_transport
typedef image_transport::ImageTransport::ImageConstPtr ImageMsgPtr;

struct SubscriberParams {
  bool enable_topic_statistics{false};
  SensorDiagnosticsRegistra diagnostics_registra;
};

/**
 * @brief
 * Heavily inspiried by the OKVIS2 implementation:
 * https://github.com/ethz-mrl/okvis2/blob/main/okvis_ros2/include/okvis/ros2/Subscriber.hpp
 */
class Subscriber : public DataReader {
 public:
  DYNO_POINTER_TYPEDEFS(Subscriber)

  // NOTE: ground truth subscription handled via ros param gotten through node
  Subscriber(SensorSystem::Ptr sensor_system,
             std::shared_ptr<rclcpp::Node> node,
             const SubscriberParams& params = {});
  ~Subscriber() = default;

  /** No end to the dataset */
  int datasetSize() const override { return -1; }
  /* True while not shutdown */
  bool spin() override;
  /* Disconnects all subscriber */
  void shutdown() override;

  CanonicalSensorRig::Ptr sensorRig() const override;

 private:
  void imageCallback(const ImageMsgPtr& msg, unsigned int stream_index);

  bool addImages(Timestamp timestamp,
                 const std::map<size_t, ImageMsgPtr>& image_msgs);

  void registerImageSyncDiagnostics(
      const SensorSystem::Ptr sensor_system,
      SensorDiagnosticsRegistra& diagnostics_registra);

 private:
  /**
   * @brief Convers a sensor_msgs::msg::Image to a cv::Mat while testing that
   * the input has the correct datatype for an RGB image (as defined by
   * ImageType::RGBMono).
   *
   * @param img_msg const ImageMsgPtr&
   * @return const cv::Mat
   */
  const cv::Mat readRgbRosImage(const ImageMsgPtr& img_msg) const;

  /**
   * @brief Convers a sensor_msgs::msg::Image to a cv::Mat while testing that
   * the input has the correct datatype for an Depth image (as defined by
   * ImageType::Depth).
   *
   * @param img_msg const ImageMsgPtr&
   * @return const cv::Mat
   */
  const cv::Mat readDepthRosImage(const ImageMsgPtr& img_msg) const;

  /**
   * @brief Convers a sensor_msgs::msg::Image to a cv::Mat while testing that
   * the input has the correct datatype for an Optical Flow image (as defined by
   * ImageType::OpticalFlow).
   *
   * @param img_msg const ImageMsgPtr&
   * @return const cv::Mat
   */
  const cv::Mat readFlowRosImage(const ImageMsgPtr& img_msg) const;

  /**
   * @brief Convers a sensor_msgs::msg::Image to a cv::Mat while testing that
   * the input has the correct datatype for an Motion Mask image (as defined by
   * ImageType::MotionMask).
   *
   * @param img_msg const ImageMsgPtr&
   * @return const cv::Mat
   */
  const cv::Mat readMaskRosImage(const ImageMsgPtr& img_msg) const;

  /**
   * @brief Helper function to convert a ROS Image message to a CvImageConstPtr
   * via the cv bridge.
   *
   * @param img_msg const ImageMsgPtr&
   * @return const cv_bridge::CvImageConstPtr
   */
  const cv_bridge::CvImageConstPtr readRosImage(
      const ImageMsgPtr& img_msg) const;

  /**
   * @brief Helper function to convert a
   * sensor_msgs::msg::Image::ConstSharedPtr& to a cv::Mat with the right
   * datatype.
   *
   * The datatype is specified from the template IMAGETYPE::OpenCVType and
   * ensures the passed in image has the correct datatype for the desired
   * IMAGETYPE.
   *
   * ROS will be shutdown if the incoming image has an incorrect type.
   *
   * @tparam IMAGETYPE
   * @param img_msg  const ImageMsgPtr&
   * @return const cv::Mat
   */
  template <typename IMAGETYPE>
  const cv::Mat convertRosImage(const ImageMsgPtr& img_msg) const {
    const cv_bridge::CvImageConstPtr cvb_image = readRosImage(img_msg);
    try {
      const cv::Mat img = cvb_image->image;
      image_traits<IMAGETYPE>::validate(img);
      return img;

    } catch (const InvalidImageTypeException& exception) {
      RCLCPP_FATAL_STREAM(node_->get_logger(),
                          image_traits<IMAGETYPE>::name()
                              << " Image msg was of the wrong type (validate "
                                 "failed with exception "
                              << exception.what() << "). "
                              << "ROS encoding type used was "
                              << cvb_image->encoding);
      rclcpp::shutdown();
      return cv::Mat();
    }
  }

 private:
  SensorSystem::Ptr sensor_system_;
  std::shared_ptr<rclcpp::Node> node_;
  image_transport::TransportHints transport_hints_;
  rclcpp::QoS image_qos_;

  typedef std::function<cv::Mat(ImageMsgPtr)> ReadImageFunc;
  typedef std::unordered_map<StreamConfig::Types, ReadImageFunc>
      ReadImageFuncMap;
  // Images types to function that loads and processes the image correctly
  // according to the expected stream type
  ReadImageFuncMap read_image_functions_;

  /// @}
  /// @name Node and subscriber related
  /// @{
  std::shared_ptr<image_transport::ImageTransport> img_transport_;
  std::vector<image_transport::Subscriber> image_subscribers_;

  std::vector<SensorDiagnosticsBase::Ptr> image_stream_diagnostics_;
  SensorSyncDiagnostics::Ptr image_sync_diagnostics_;

  rclcpp::CallbackGroup::SharedPtr imu_callback_group_;
  using ImuAdaptedType =
      rclcpp::adapt_type<dyno::ImuMeasurement>::as<sensor_msgs::msg::Imu>;
  rclcpp::Subscription<ImuAdaptedType>::SharedPtr imu_sub_;
  std::mutex time_mutex_;  ///< Lock when accessing time

  //! Next frame id (as its number: std::atomic has no arithmetic for NamedId)
  std::atomic<FrameId::value_type> driving_frame_id_{0};

  std::mutex images_received_mutex_;  ///< Lock when accessing buffer.
  std::vector<std::map<Timestamp, ImageMsgPtr>>
      images_received_;  ///< Images obtained&buffered (to sync).
};

}  // namespace dyno
