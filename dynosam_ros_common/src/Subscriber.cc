#include "dynosam_ros_common/Subscriber.hpp"

#include "dynosam_common/utils/TimingStats.hpp"
#include "sensor_msgs/image_encodings.hpp"

namespace dyno {

Subscriber::Subscriber(SensorSystem::Ptr sensor_system,
                       std::shared_ptr<rclcpp::Node> node,
                       const SubscriberParams& params)
    : sensor_system_(sensor_system),
      node_(node),
      transport_hints_([this]() {
        // at least on kilted and also on rolling the transport hints does not
        // actually declare the paramter, so we should do so so its visible
        // externally to the note
        node_->declare_parameter<std::string>("image_transport", "raw");
        return image_transport::TransportHints(node_.get(), "raw");
      }()),
      image_qos_([this]() {
        const int queue_size =
            ros::Parameter::Builder(node_.get(), "image_queue_size", 1000)
                .description("Queue size for the image subscriber(s)")
                .finish()
                .get<int>();

        return rclcpp::SensorDataQoS()
            .keep_last(static_cast<size_t>(queue_size))
            .reliable();
      }()),
      read_image_functions_([this]() {
        return ReadImageFuncMap{
            {StreamConfig::Types::RGBMono,
             [&](ImageMsgPtr msg) -> cv::Mat {
               return this->readRgbRosImage(msg);
             }},
            {StreamConfig::Types::Depth,
             [&](ImageMsgPtr msg) -> cv::Mat {
               return this->readDepthRosImage(msg);
             }},
            {StreamConfig::Types::OpticalFlow,
             [&](ImageMsgPtr msg) -> cv::Mat {
               return this->readFlowRosImage(msg);
             }},
            {StreamConfig::Types::Mask, [&](ImageMsgPtr msg) -> cv::Mat {
               return this->readMaskRosImage(msg);
             }}};
      }()) {
  if (!sensor_system->isInitalised()) {
    throw DynosamException(
        "dyno::Subscriber provided a SensorSystem that is not initalised!");
  }

  image_subscribers_.resize(sensor_system->numCameraStreams());
  images_received_.resize(sensor_system->numCameraStreams());
  image_stream_diagnostics_.resize(sensor_system->numCameraStreams());

  // set up image reception
  img_transport_.reset(new image_transport::ImageTransport(node));

  SensorDiagnosticsRegistra diagnostics_registra = params.diagnostics_registra;
  // as a potentially temporary solution start the imu subscriber before the
  // images so we at least have imu measurements before the first image should
  // habdle this better in the data-provider
  if (sensor_system_->imuEnabled()) {
    RCLCPP_INFO_STREAM(node_->get_logger(), "Imu enabled. Subscribing...");
    imu_callback_group_ =
        node_->create_callback_group(rclcpp::CallbackGroupType::Reentrant);

    rclcpp::SubscriptionOptions imu_sub_options;
    imu_sub_options.callback_group = imu_callback_group_;

    if (params.enable_topic_statistics) {
      imu_sub_options.topic_stats_options.state =
          rclcpp::TopicStatisticsState::Enable;
      RCLCPP_INFO_STREAM(node->get_logger(),
                         "Enabling IMU subscription statistics");
    }

    SensorDiagnosticsBase::Ptr imu_diagnostics =
        diagnostics_registra.create("IMU");

    imu_sub_ = node_->create_subscription<ImuAdaptedType>(
        "/dynosam/imu", rclcpp::SensorDataQoS(),
        [&, imu_diagnostics](const dyno::ImuMeasurement& imu) -> void {
          if (!imu_single_input_callback_) {
            RCLCPP_ERROR_THROTTLE(
                node_->get_logger(), *node_->get_clock(), 1000,
                "Imu callback triggered but "
                "imu_single_input_callback_ is not registered!");
            return;
          }
          // // TODO: is this going to add substantial delay?
          // dyno::utils::ChronoTimingStats t("subscriber.imu");
          imu_diagnostics->tick();
          imu_single_input_callback_(imu);
        },
        imu_sub_options);
  }

  rclcpp::SubscriptionOptions subscriber_options;
  if (params.enable_topic_statistics) {
    subscriber_options.topic_stats_options.state =
        rclcpp::TopicStatisticsState::Enable;
    RCLCPP_INFO_STREAM(node->get_logger(),
                       "Enabling Image subscription statistics");
  }

  // set internal image_sync_diagnostics_ and register with diagnostics_registra
  registerImageSyncDiagnostics(sensor_system, diagnostics_registra);

  auto createImageStreamDiagnostics =
      [](const std::string& stream_name,
         SensorDiagnosticsRegistra& diagnostics_registra)
      -> SensorDiagnosticsBase::Ptr {
    std::string formatted_stream_name = stream_name;
    formatted_stream_name[0] =
        std::toupper(static_cast<unsigned char>(formatted_stream_name[0]));
    return diagnostics_registra.create(formatted_stream_name + " image stream");
  };

  // set up callbacks
  for (size_t i = 0; i < sensor_system->numCameraStreams(); ++i) {
    const std::string stream_name = sensor_system->streamName(i);
    const std::string topic = "/dynosam/" + stream_name + "/image_raw";
    RCLCPP_INFO_STREAM(node_->get_logger(),
                       "Subscribing to image topic "
                           << topic << " with transport type: "
                           << transport_hints_.getTransport());

    image_stream_diagnostics_[i] =
        createImageStreamDiagnostics(stream_name, diagnostics_registra);

    image_subscribers_[i] = img_transport_->subscribe(
        topic, image_qos_.get_rmw_qos_profile(),
        // 30 * sensor_system->numCameraStreams(),
        std::bind(&Subscriber::imageCallback, this, std::placeholders::_1, i),
        image_transport::ImageTransport::VoidPtr(), &transport_hints_,
        subscriber_options);
  }
}

bool Subscriber::spin() { return !shutdown_; }
void Subscriber::shutdown() {
  shutdown_ = true;
  // stop callbacks
  for (size_t i = 0; i < sensor_system_->numCameraStreams(); ++i) {
    image_subscribers_[i].shutdown();
  }

  if (imu_sub_) {
    imu_sub_.reset();
  }
}

CanonicalSensorRig::Ptr Subscriber::sensorRig() const { return sensor_system_; }

void Subscriber::imageCallback(const ImageMsgPtr& msg,
                               unsigned int stream_index) {
  static constexpr Timestamp kDynoThresholdSync = 0.01;

  const Timestamp timestamp = ros::fromRosTime(msg->header.stamp);
  images_received_.at(stream_index)[toNSec(timestamp)] = msg;
  image_stream_diagnostics_.at(stream_index)->tick();

  dyno::utils::ChronoTimingStats t("subscriber.image_cb");

  // try sync
  // std::lock_guard<std::mutex> lock(time_mutex_);
  std::set<uint64_t> all_times;
  const int num_streams = images_received_.size();
  for (int i = 0; i < num_streams; ++i) {
    for (const auto& entry : images_received_.at(i)) {
      all_times.insert(entry.first);
    }
  }
  for (const auto& time : all_times) {
    // note: ordered old to new
    std::vector<uint64_t> syncedTimes(num_streams, 0);
    std::vector<Timestamp> syncedTimesSeconds(num_streams, 0);
    std::map<size_t, ImageMsgPtr> images;
    Timestamp tcheck = fromNSec(time);

    bool synced = true;
    for (int i = 0; i < num_streams; ++i) {
      bool syncedi = false;
      for (const auto& entry : images_received_.at(i)) {
        Timestamp ti = fromNSec(entry.first);
        if (fabs((tcheck - ti)) < kDynoThresholdSync) {
          syncedTimes.at(i) = entry.first;
          syncedTimesSeconds.at(i) = ti;
          images[i] = images_received_.at(i).at(entry.first);
          syncedi = true;
          break;
        }
      }
      if (!syncedi) {
        synced = false;
        image_sync_diagnostics_->registerUnsynchronizable();
        break;
      }
    }
    if (synced) {
      image_sync_diagnostics_->tick(syncedTimesSeconds);
      addImages(tcheck, images);
      // remove all the older stuff from buffer
      for (int i = 0; i < num_streams; ++i) {
        const int size0 = images_received_.at(i).size();
        auto end = images_received_.at(i).find(syncedTimes.at(i));
        if (end != images_received_.at(i).end()) {
          ++end;
        }
        images_received_.at(i).erase(images_received_.at(i).begin(), end);
        const int size1 = images_received_.at(i).size();
        if (size0 - size1 > 1) {
          image_sync_diagnostics_->registerDroppedMessage();
          LOG(WARNING) << "dropped " << size0 - size1 - 1
                       << " unsyncable frame(s) of camera " << i
                       << " before t=" << tcheck;
        }
      }
    }
  }
}

bool Subscriber::addImages(Timestamp timestamp,
                           const std::map<size_t, ImageMsgPtr>& image_msgs) {
  if (!image_container_callback_) {
    return false;
  }

  dyno::utils::ChronoTimingStats t("subscriber.add_images");

  std::map<size_t, cv::Mat> images;
  for (const auto& [i, msg] : image_msgs) {
    // read and process image based on config type
    cv::Mat image = read_image_functions_[sensor_system_->streamType(i)](msg);
    images[i] = image;
  }

  CHECK_GE(images.size(), 2);
  const cv::Mat depth_rig0 = images.at(0);
  const cv::Mat depth_rig1 = images.at(1);

  cv::Mat depth_rig0_processed, depth_rig1_processed;
  sensor_system_->calibrateDetphRig(depth_rig0, depth_rig1,
                                    depth_rig0_processed, depth_rig1_processed);

  auto image_container =
      std::make_shared<ImageContainer>(driving_frame_id_, timestamp);
  driving_frame_id_++;

  // for now only support rgb+depth/stereo
  // TODO: it would be MUCH better to map the image stream names to the names
  // expected by the image container...
  image_container->rgb(depth_rig0_processed);
  if (sensor_system_->depthRigType() == DepthRigType::RGBD) {
    image_container->depth(depth_rig1_processed);
  } else if (sensor_system_->depthRigType() == DepthRigType::Stereo) {
    image_container->rightRgb(depth_rig1_processed);
  } else {
    throw DynosamException("Unknown DepthRigType!");
  }

  // process other streams
  images.erase(0);
  images.erase(1);
  for (const auto& [i, image] : images) {
    // TODO: Which kind of mask!? need name associated with it!! For now just do
    // motion mask
    if (sensor_system_->streamType(i) == StreamConfig::Types::Mask) {
      image_container->objectMotionMask(image);
    }
  }

  // LOG(INFO) << image_container->toString();
  image_container_callback_(image_container);
  return true;
}

void Subscriber::registerImageSyncDiagnostics(
    const SensorSystem::Ptr sensor_system,
    SensorDiagnosticsRegistra& diagnostics_registra) {
  std::stringstream ss;
  ss << sensor_system->depthRigType() << " synchronizer";
  image_sync_diagnostics_ = std::make_shared<SensorSyncDiagnostics>(ss.str());
  diagnostics_registra.registerTask(ss.str(), image_sync_diagnostics_);
}

// specalise conversion function for depth image to handle the case we are given
// float32 and 16UC1 bit images
template <>
inline const cv::Mat Subscriber::convertRosImage<ImageType::Depth>(
    const ImageMsgPtr& img_msg) const {
  const cv_bridge::CvImageConstPtr cvb_image = readRosImage(img_msg);
  const cv::Mat img = cvb_image->image;

  try {
    image_traits<ImageType::Depth>::validate(img);
    return img;

  } catch (const InvalidImageTypeException& exception) {
    // handle the case its a float32
    if (img.type() == CV_32FC1) {
      cv::Mat depth64;
      img.convertTo(depth64, CV_64FC1);
      image_traits<ImageType::Depth>::validate(depth64);
      return depth64;
    } else if (img.type() == CV_16UC1) {
      cv::Mat depth64;
      img.convertTo(depth64, CV_64FC1);
      image_traits<ImageType::Depth>::validate(depth64);
      return depth64;
    }

    RCLCPP_FATAL_STREAM(node_->get_logger(),
                        image_traits<ImageType::Depth>::name()
                            << " Image msg was of the wrong type (validate "
                               "failed with exception "
                            << exception.what() << "). "
                            << "ROS encoding type used was "
                            << cvb_image->encoding);

    rclcpp::shutdown();
    return cv::Mat();
  }
}

/// @brief Ensure that the final image is in the right format (either mono8 or
/// bgr8)
/// @param cvb_image
/// @return
static cv::Mat convertRgbMonoFromEncoding(
    const cv_bridge::CvImageConstPtr cvb_image) {
  cv::Mat img = cvb_image->image;
  const std::string& encoding = cvb_image->encoding;

  // encodings already in desired format
  if (encoding == sensor_msgs::image_encodings::BGR8 ||
      encoding == sensor_msgs::image_encodings::MONO8) {
    return img;
  }

  // Convert all colour images to BGR8.
  if (encoding == sensor_msgs::image_encodings::RGB8) {
    cv::cvtColor(img, img, cv::COLOR_RGB2BGR);
  } else if (encoding == sensor_msgs::image_encodings::RGBA8) {
    cv::cvtColor(img, img, cv::COLOR_RGBA2BGR);
  } else if (encoding == sensor_msgs::image_encodings::BGRA8) {
    cv::cvtColor(img, img, cv::COLOR_BGRA2BGR);
  } else {
    throw std::runtime_error(
        "Unsupported image encoding for ImageType::RGBMono: " + encoding);
  }

  return img;
}

template <>
inline const cv::Mat Subscriber::convertRosImage<ImageType::RGBMono>(
    const ImageMsgPtr& img_msg) const {
  const cv_bridge::CvImageConstPtr cvb_image = readRosImage(img_msg);
  cv::Mat img = convertRgbMonoFromEncoding(cvb_image);

  try {
    image_traits<ImageType::RGBMono>::validate(img);
    return img;

  } catch (const InvalidImageTypeException& exception) {
    RCLCPP_FATAL_STREAM(node_->get_logger(),
                        image_traits<ImageType::RGBMono>::name()
                            << " Image msg was of the wrong type (validate "
                               "failed with exception "
                            << exception.what() << "). "
                            << "ROS encoding type used was "
                            << cvb_image->encoding);

    rclcpp::shutdown();
    return cv::Mat();
  }
}

const cv::Mat Subscriber::readRgbRosImage(const ImageMsgPtr& img_msg) const {
  return convertRosImage<ImageType::RGBMono>(img_msg);
}

const cv::Mat Subscriber::readDepthRosImage(const ImageMsgPtr& img_msg) const {
  return convertRosImage<ImageType::Depth>(img_msg);
}

const cv::Mat Subscriber::readFlowRosImage(const ImageMsgPtr& img_msg) const {
  return convertRosImage<ImageType::OpticalFlow>(img_msg);
}

const cv::Mat Subscriber::readMaskRosImage(const ImageMsgPtr& img_msg) const {
  return convertRosImage<ImageType::MotionMask>(img_msg);
}

const cv_bridge::CvImageConstPtr Subscriber::readRosImage(
    const ImageMsgPtr& img_msg) const {
  CHECK(img_msg);
  cv_bridge::CvImageConstPtr cv_ptr;
  try {
    // important to copy to ensure that memory does not go out of scope (which
    // it seems to !!!)
    cv_ptr = cv_bridge::toCvCopy(img_msg);
  } catch (cv_bridge::Exception& exception) {
    RCLCPP_FATAL(node_->get_logger(), "cv_bridge exception: %s",
                 exception.what());
    rclcpp::shutdown();
  }
  return cv_ptr;
}

}  // namespace dyno
