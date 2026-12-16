#include "dynosam2_ros/Dynosam2Node.hpp"

#include <gflags/gflags.h>

#include "dynosam2_ros/Dynosam2Node-impl.hpp"
#include "dynosam2_ros/impl/SystemMonitors.hpp"
#include "dynosam_common/logger/Logger.hpp"
#include "dynosam_common/utils/FileSystem.hpp"
#include "dynosam_common/utils/Statistics.hpp"
#include "dynosam_ros_common/CameraSystem.hpp"
#include "dynosam_ros_common/RosUtils.hpp"
#include "dynosam_ros_common/Subscriber.hpp"
#include "rosgraph_msgs/msg/clock.hpp"

DEFINE_int32(
    data_provider_type, 0,
    "Which data provider (loader) to use. Associated with specific datasets");

namespace dyno2 {

/* Check dyno params match the sensor configuration and update the params if
 * needed*/
static bool reconfigure(const SensorMode& sensor_mode,
                        PipelineParameters& parameters);

static std::string getFilePathFromParams(rclcpp::Node* node,
                                         const std::string& param_name,
                                         const std::string& description) {
  // use non-default version so that Builder throws exception if no
  // parameter is provided on the param server
  const std::string path = dyno::ros::Parameter::Builder(node, param_name)
                               .description(description)
                               .finish()
                               .get<std::string>();
  dyno::utils::throwExceptionIfPathInvalid(path);
  return path;
}

/// @brief
/// @tparam T Derived PipelineBase class
/// @param ptr
/// @return
template <typename T>
static dyno::Spinner::UniquePtr makePipelineSpinner(std::unique_ptr<T>& ptr) {
  return std::make_unique<dyno::Spinner>(std::bind(&T::spin, ptr.get()),
                                         ptr->moduleName() + "-spinner");
}

static const auto params_path_message =
    "Path to folder containing dynosam2.yaml file or a direct path to a .yaml "
    "file";

Dynosam2Node::Impl::Impl(rclcpp::Node& node) : node_(node), params_path_(node) {
  rclcpp::Node* node_ptr = &node_;
  RCLCPP_INFO_STREAM(node_.get_logger(), "Starting Dynosam2Node");

  std::string cuda_enabled_message;
  if (!dyno::utils::opencvCudaAvailable(&cuda_enabled_message)) {
    throw std::runtime_error(cuda_enabled_message);
  }
  RCLCPP_INFO_STREAM(node_.get_logger(), cuda_enabled_message);

  diagnostics_updater_ =
      std::make_unique<dyno::DynoDiagnosticsTaskManager>(node_ptr);
  auto lifecycle_monitor = std::make_shared<LifecycleMonitor>();
  diagnostics_updater_->registerTask("ROS2 Application", lifecycle_monitor);

  PipelineParameters system_parameters;
  loadParameters(system_parameters);

  auto context = node_.get_node_options().context();
  on_shutdown_handle_ = context->add_on_shutdown_callback([context]() {
    LOG(INFO) << "ROS shutdown reason: " << context->shutdown_reason();
  });

  // load dataset reader
  const bool is_online = isOnline();
  if (is_online) {
    auto mode_param = dyno::ros::Parameter::Builder(&node_, "input_image_mode",
                                                    "rgb+aligned_depth")
                          .description(
                              "Specify sensor and camera stream modes (ie. "
                              "rgb+aligned_depth, "
                              "+stereo, +imu etc.)")
                          .finish();

    dyno::SensorMode sensor_mode(mode_param.get<std::string>());
    reconfigure(sensor_mode, system_parameters);

    lifecycle_monitor->setSensorMode(sensor_mode.rawSensorMode());

    // TODO: for now, just assume that the params path is actually just a file
    // (ie path to dynosam2.yaml!)
    //  this might not be true and then we should assume to get the files from
    //  inside this folder
    dyno::LoadingSourceParams loading_sources;
    loading_sources.camera_yaml_path = params_path_.camera_param_file_path;
    loading_sources.imu_yaml_path = params_path_.imu_param_file_path;
    loading_sources.cameras_from_ros = true;

    dyno::SensorSystem::Ptr sensor_system =
        std::make_shared<dyno::SensorSystem>(
            node_.create_sub_node("dataprovider"), sensor_mode.depthRigType(),
            loading_sources);

    for (const auto& configs : sensor_mode.configs()) {
      sensor_system->addCamera(configs);
    }

    sensor_system->enableImu(sensor_mode.useImu());

    try {
      // maybe thrown when getting ROS topics for sensor calibration etc
      sensor_system->finalise();
    } catch (const dyno::DynosamException& e) {
      context->shutdown("Sensor system failed to initalise.");
      return;
    }

    // Attempt initial pose alignmnet (only valid if IMU provided)
    system_parameters.frontend.attempt_initial_pose_alignment = true;
    // Assume we don't get ground truth with online system
    system_parameters.debug.log_trajectories = false;

    // do better with the subnodes
    dyno::SubscriberParams subscriber_params;
    subscriber_params.enable_topic_statistics = false;
    // record diagnostics for subscriber
    subscriber_params.diagnostics_registra =
        dyno::SensorDiagnosticsRegistra(diagnostics_updater_.get());

    try {
      auto subscriber = std::make_shared<dyno::Subscriber>(
          sensor_system, node_.create_sub_node("images"), subscriber_params);
      data_reader_ = subscriber;
    } catch (const std::exception& e) {
      context->shutdown("Subscriber system failed to initalise: " +
                        std::string(e.what()));
      return;
    }
  } else {
    std::string dataset_path(getFilePathFromParams(&node_, "dataset_path",
                                                   "Path to dataset folder"));

    RCLCPP_INFO_STREAM(node_.get_logger(),
                       "Loading dataset from: " << dataset_path);

    lifecycle_monitor->setSensorMode("dataset");
    const dyno::DatasetType dataset_type =
        static_cast<dyno::DatasetType>(FLAGS_data_provider_type);
    data_reader_ = dyno::DataProviderFactory::Create(
        dataset_path, std::string(""), dataset_type);

    // hack for now while Usyd4d has no masks!
    if (dataset_type == dyno::DatasetType::USYD4D) {
      system_parameters.frontend.prefer_provided_object_detection = false;
    }

    // we assume we are already aligned with the ground truth from the datasets
    // so skip initial alignment step
    system_parameters.frontend.attempt_initial_pose_alignment = false;
  }
  CHECK_NOTNULL(data_reader_);

  auto sensor_rig = data_reader_->sensorRig();
  CHECK_NOTNULL(sensor_rig);

  // now sensor systems are up we initalise pre callback
  // Register the pre-shutdown callback and store the handle
  pre_shutdown_handle_ =
      context->add_pre_shutdown_callback([&, lifecycle_monitor]() {
        RCLCPP_INFO_STREAM(node_.get_logger(),
                           "Shutdown callback recieved for Dynosam2 node: "
                           "beginning shutdown!");

        lifecycle_monitor->setState(SystemState::SHUTTING_DOWN);
        diagnostics_updater_->forceUpdate();
        handleProcessShutdown();
      });

  // setup slam
  slam_ = std::make_shared<DynamicSlam>(system_parameters, sensor_rig);
  auto slam_diagnostics = slam_->getDiagnostics();
  diagnostics_updater_->registerTask("Dynamic SLAM", slam_diagnostics);

  constexpr static bool kRunParallel = true;

  VLOG(10) << "Sensor Rig: " << *sensor_rig;
  data_interface_ =
      std::make_unique<dyno::DataInterfacePipeline>(sensor_rig, kRunParallel);

  data_reader_->registerImageContainerCallback(
      std::bind(&dyno::DataInterfacePipeline::fillImageContainerQueue,
                data_interface_.get(), std::placeholders::_1));

  // ground truth
  data_reader_->registerGroundTruthPacketCallback(
      std::bind(&dyno::DataInterfacePipeline::addGroundTruthPacket,
                data_interface_.get(), std::placeholders::_1));

  // register single and multi IMU callbacks to the data loader
  data_reader_->registerImuSingleCallback(
      std::bind(static_cast<void (dyno::DataInterfacePipeline::*)(
                    const dyno::ImuMeasurement&)>(
                    &dyno::DataInterfacePipeline::fillImuQueue),
                data_interface_.get(), std::placeholders::_1));

  data_reader_->registerImuMultiCallback(
      std::bind(static_cast<void (dyno::DataInterfacePipeline::*)(
                    const dyno::ImuMeasurements&)>(
                    &dyno::DataInterfacePipeline::fillImuQueue),
                data_interface_.get(), std::placeholders::_1));

  // preprocessing
  data_interface_->registerImageContainerPreprocessor(
      std::bind(&dyno::DataReader::imageContainerPreprocessor,
                data_reader_.get(), std::placeholders::_1));

  // push data to SLAM pipeline
  data_interface_->registerOutputQueue(&input_queue_);

  if (!is_online) {
    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub =
        node_.create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);
    data_interface_->registerPreQueueContainerCallback(
        [clock_pub](const ImageContainer::Ptr image_container) -> void {
          auto msg = rosgraph_msgs::msg::Clock();
          msg.clock = dyno::ros::toRosTime(image_container->timestamp());
          CHECK_NOTNULL(clock_pub)->publish(msg);
        });

  } else {
    // this function is called prior to the image container being pushed onto
    // the processing queue and therefore is a very-good approximation of the
    // latest data coming directly from ros
    data_interface_->registerPreQueueContainerCallback(
        [&,
         slam_diagnostics](const ImageContainer::Ptr image_container) -> void {
          TimeDetail time_detail;
          // cureent ROS time
          time_detail.real_time = dyno::ros::fromRosTime(node_.now());
          time_detail.image_time = image_container->timestamp();
          time_detail.fid = image_container->frameId();
          // alert the SLAM diagnostics as to the msot recent image in the
          // processing queue
          slam_diagnostics->updateImageSyncTimeDetail(time_detail);
        });
  }

  pipeline_ = std::make_unique<DynamicSlamPipeline>("dynosam2-pipeline",
                                                    &input_queue_, slam_);

  pipeline_->parallelRun(kRunParallel);

  using ExceptionShutdownContext = dyno::PipelineBase::ExceptionShutdownContext;
  auto on_pipeline_exception_callback =
      [&](const ExceptionShutdownContext& context) {
        RCLCPP_ERROR_STREAM(
            node_.get_logger(),
            "Pipeline " << context.name
                        << " encountered exception: " << context.e.what());
        are_pipelines_okay_.exchange(false, std::memory_order_acq_rel);
      };
  // if SLAM failed with any exception, propogate error and kill the Node
  // safetly
  pipeline_->registerOnExceptionCallback(on_pipeline_exception_callback);

  const SlamBackend& estimator = slam_->getEstimator();
  auto viz_node = node_.create_sub_node("output");
  viz_ = std::make_unique<DynamicSlamVisualizerRos>(
      viz_node, sensor_rig, &estimator, &viz_publication_queue_);
  publication_output_.registerQueue(&viz_publication_queue_);

  dyno::ImageDisplayQueue* display_queue = &display_queue_;
  viz_->parallelRun(kRunParallel);
  // enable image displayer
  viz_->setDisplayQueue(display_queue);
  viz_->addImageDisplay(std::make_shared<SmartOpenCvDisplayer>());

  auto gt_node = node_.create_sub_node("ground_truth");
  viz_->setGroundTruth(data_interface_->getSharedGroundTruth(), gt_node);

  // ROS image displayer that will use images pulled from the display_queue
  auto ros_image_displayer = std::make_shared<RosImageDisplayer>(viz_node);
  // matches name currently in DynamicSLAM
  // eventually maybe the DynamicSlamVisualizerRos will draw some images too?
  ros_image_displayer->setupImageTopic("Tracks", "visual_tracks");
  viz_->addImageDisplay(ros_image_displayer);

  if (system_parameters.debug.log_trajectories) {
    RCLCPP_INFO_STREAM(node_.get_logger(),
                       "Writing output trajectory log files!");
    output_trajectory_ = std::make_shared<OutputTrajectory>(&estimator);
    output_trajectory_->setGroundTruth(data_interface_->getSharedGroundTruth());

    output_trajectory_pipeline_ = std::make_unique<OutputTrajectoryPipeline>(
        "trajectory-writer", &trajectory_publication_queue_,
        [output_trajectory = output_trajectory_](
            const PublicationData::ConstPtr& input) -> void {
          output_trajectory->logOdometries(input);
        },
        kRunParallel);
    publication_output_.registerQueue(&trajectory_publication_queue_);
  }

  // connect pipeline to its consumers (viz and, optionally, trajectory logging)
  // NOTE: all consumer queues must be registered with publication_output_
  // before any spinner starts, as the handler is not thread-safe to modify
  slam_->setPublicationInterface(&publication_output_);
  slam_->setImageDisplayQueue(display_queue);

  // launch spinners
  viz_spinner_ = makePipelineSpinner(viz_);
  data_interface_spinner_ = makePipelineSpinner(data_interface_);
  pipeline_spinner_ = makePipelineSpinner(pipeline_);
  if (output_trajectory_pipeline_) {
    output_trajectory_spinner_ =
        makePipelineSpinner(output_trajectory_pipeline_);
  }

  lifecycle_monitor->setState(SystemState::RUNNING);

  // must obtain monitor and context by copy
  auto spinOnce = [&, lifecycle_monitor, context]() -> void {
    // lock mutex here, if we're in the handleProcessShutdown we will then block
    // until shutdown has occured at which point the shutdown_started_ will
    // return true!
    std::unique_lock<std::mutex> lock(lifecycle_mutex_);
    // ctr-c has been recieved and we've already started to shutdown!
    if (shutdown_started_.load()) {
      return;
    }

    std::string shutdown_reason;
    if (!(data_reader_->spin() || pipeline_->isWorking())) {
      shutdown_reason = "Dynosam2 pipeline has finished processing all data";
    }

    if (!are_pipelines_okay_.load()) {
      shutdown_reason = "Dynosam2 pipelines have failed. Cleaning up!";
    }

    if (!shutdown_reason.empty()) {
      // context->shutdown runs the pre-shutdown callback synchronously on this
      // thread, which calls handleProcessShutdown and locks lifecycle_mutex_:
      // release it first or this thread deadlocks on itself
      lock.unlock();
      context->shutdown(shutdown_reason);
      return;
    }

    // do display
    // even if nothing is connected to the display queue, this will ensure
    // memory does not grow as we will try and pull images from the display
    // queue
    viz_->displayImages();
    lifecycle_monitor->recordHeartBeat();
  };
  // NOTE: MUST be MutuallyExclusive to prevent execution in parallel to itself
  spin_timer_group_ = node_ptr->create_callback_group(
      rclcpp::CallbackGroupType::MutuallyExclusive);
  spin_timer_ = node_ptr->create_wall_timer(std::chrono::milliseconds(20),
                                            spinOnce, spin_timer_group_);
}

Dynosam2Node::Impl::~Impl() {
  auto context = node_.get_node_options().context();
  if (context) {
    context->remove_pre_shutdown_callback(pre_shutdown_handle_);
    context->remove_on_shutdown_callback(on_shutdown_handle_);
  }
  shutdown();
}

bool Dynosam2Node::Impl::loadParameters(PipelineParameters& parameters) {
  RCLCPP_INFO_STREAM(node_.get_logger(),
                     "Loading Dynosam2 params from file: "
                         << params_path_.dynosam2_param_file_path);

  parameters.loadFromYaml(params_path_.dynosam2_param_file_path);
  return true;
}

bool Dynosam2Node::Impl::isOnline() {
  dyno::ros::Parameter is_online_param =
      dyno::ros::Parameter::Builder(&node_, "online", false)
          .description("If the online DataReader should be used")
          .finish();
  return is_online_param.get<bool>();
}

void Dynosam2Node::Impl::handleProcessShutdown() {
  std::unique_lock<std::mutex> lock(lifecycle_mutex_);

  LOG(INFO) << "Starting Dynosam2Node::Impl::handleProcessShutdown";

  if (shutdown_started_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  // This callback executes on the ROS signal-handling thread.
  // Do not attempt to spin the executor or wait for another
  // executor callback to execute.
  if (output_trajectory_) {
    output_trajectory_->logFullTrajectory();
  }

  // Stop processing and release application resources.
  // Do not call rclcpp::shutdown() here: the context is
  // already in the process of shutting down.
  LOG(INFO) << "Starting Dynosam2Node::Impl::shutdown";
  shutdown();
  LOG(INFO) << "Finished Dynosam2Node::Impl::handleProcessShutdown";
}

void Dynosam2Node::Impl::shutdown() {
  static std::atomic_bool is_shutdown{false};
  if (is_shutdown.exchange(true, std::memory_order_acq_rel)) {
    return;
  }

  RCLCPP_INFO(node_.get_logger(), "Shutting down Dynosam2 node");
  if (spin_timer_) spin_timer_.reset();
  if (data_reader_) data_reader_->shutdown();
  if (data_interface_) data_interface_->shutdown();
  if (pipeline_) pipeline_->shutdown();
  if (viz_) viz_->shutdown();
  if (output_trajectory_pipeline_) output_trajectory_pipeline_->shutdown();

  if (data_interface_spinner_) data_interface_spinner_->shutdown();
  if (pipeline_spinner_) pipeline_spinner_->shutdown();
  if (viz_spinner_) viz_spinner_->shutdown();
  if (output_trajectory_spinner_) output_trajectory_spinner_->shutdown();
  //  stop diagnostic updater before pipeline as all the pipeline owns
  //  the memory for all diagnostics tasks which are only stored in the
  //  updater with references/raw pointers
  if (diagnostics_updater_) diagnostics_updater_.reset(nullptr);

  // must explicitly call reset before slam_ becuase pipeline owns an instane
  // of the slam shared ptr. Theforefore, if we dont reset, calling
  // slam_.reset() will not actually call the destructor of slam_ and things
  // wont stop properly internally!
  if (pipeline_) pipeline_.reset();
  // this MUST call the slam_ destructor!
  if (slam_) slam_.reset();

  display_queue_.shutdown();
  viz_publication_queue_.shutdown();
  trajectory_publication_queue_.shutdown();
  LOG(INFO) << dyno::utils::Statistics::Print();

  // Timing/statistics files in --output_path (after the pipeline has stopped,
  // so no more samples are added): every sample (long format), and summaries
  writeStatisticsToFiles();
}

void Dynosam2Node::Impl::writeStatisticsToFiles() const {
  try {
    dyno::writeStatisticsSamplesToFile("statistics_samples.csv");
    dyno::writeStatisticsSummaryToFile("statistics_summary.csv");
    dyno::writeStatisticsModuleSummariesToFile();
    LOG(INFO) << "Wrote statistics to " << dyno::getOutputFilePath("");
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to write statistics files: " << e.what();
  }
}

Dynosam2Node::Impl::ParamterFileSystem::ParamterFileSystem(rclcpp::Node& node)
    : provided_params_path(
          getFilePathFromParams(&node, "params_path", params_path_message)) {
  namespace fs = std::filesystem;
  // resolve provided params path (check if folder or a provided .yaml path!)
  fs::path yaml_path;
  if (fs::is_regular_file(provided_params_path)) {
    // A file was provided directly; validate its extension.
    const std::string extension = provided_params_path.extension().string();

    if (extension != ".yaml" && extension != ".yml") {
      throw std::runtime_error(
          "Dynosam2 parameters file must have a .yaml or .yml extension: " +
          provided_params_path.string());
    }
    yaml_path = provided_params_path;
    is_provided_folder = false;
  } else if (fs::is_directory(provided_params_path)) {
    // A directory was provided; look for dynosam2.yaml inside it.
    yaml_path = provided_params_path / "dynosam2.yaml";
    is_provided_folder = true;
  } else {
    throw std::runtime_error(
        "Dynosam2 parameters path does not exist or is not a regular "
        "file/directory: " +
        provided_params_path.string());
  }

  // Resolve to an absolute path and validate the YAML file.
  yaml_path = fs::absolute(yaml_path);

  if (!fs::is_regular_file(yaml_path)) {
    throw std::runtime_error("Dynosam2 parameters YAML file does not exist: " +
                             yaml_path.string());
  }

  dynosam2_param_file_path = yaml_path;
  // by defauly assume camera/imu params exist in the file
  camera_param_file_path = dynosam2_param_file_path;
  imu_param_file_path = dynosam2_param_file_path;
  // TODO: load additional options from ROS params (ie provide cam/imu file name
  // for folder!)
  //  if a file is provided just assume that camera/imu params exist in here
}

// reconfigure any parameters for online mode
bool reconfigure(const SensorMode& sensor_mode,
                 PipelineParameters& parameters) {
  bool any_changed = false;
  auto& frontend = parameters.frontend;
  // if (frontend.prefer_provided_optical_flow &&
  //     !sensor_mode.hasStreamType(StreamConfig::Types::OpticalFlow)) {
  //   LOG(WARNING) << "Sensor mode:" << sensor_mode.rawSensorMode()
  //                << " does not include optical flow "
  //                << " but prefer_provided_optical_flow=true! DynoParams will
  //                "
  //                   "be reconfigured";
  //   frontend.prefer_provided_optical_flow = false;
  //   any_changed = true;
  // }

  if (frontend.prefer_provided_object_detection &&
      !sensor_mode.hasStreamType(StreamConfig::Types::Mask)) {
    LOG(WARNING) << "Sensor mode:" << sensor_mode.rawSensorMode()
                 << " does not include object mask "
                 << " but prefer_provided_object_detection=true! DynoParams "
                    "will be reconfigured!\n"
                 << " NOTE: ground truth object id's may now no longer match "
                    "the tracked id's from Dynosam!!!";
    frontend.prefer_provided_object_detection = false;
    any_changed = true;
  }
  return any_changed;
}

Dynosam2Node::Dynosam2Node(const rclcpp::NodeOptions& options)
    : rclcpp::Node("dynosam2_node", "dynosam", options),
      impl_(std::make_unique<Impl>(*this)) {}
Dynosam2Node::~Dynosam2Node() { impl_.reset(); }

}  // namespace dyno2

// #include <rclcpp_components/register_node_macro.hpp>
// RCLCPP_COMPONENTS_REGISTER_NODE(dyno::DynosamComposableNode)
