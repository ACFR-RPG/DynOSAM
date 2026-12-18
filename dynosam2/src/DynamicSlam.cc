#include "dynosam2/DynamicSlam.hpp"

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <tbb/task_group.h>

#include <algorithm>
#include <cmath>

#include "dynosam2/frontend/GeometryUpdater.hpp"
#include "dynosam_common/Transforms.hpp"
#include "dynosam_common/utils/TimingStats.hpp"

// prototype flags, defined in Parameters.cc
DECLARE_string(object_tracker);
DECLARE_int32(byte3d_max_prior_age);
DECLARE_int32(object_prior_velocity_span);

namespace dyno2 {

/// @brief Only retirn the last two messages in the queue to publish the latest
/// data
static constexpr int kVizMaxQueueSize{2};

DynamicSlam::DynamicSlam(const PipelineParameters& parameters,
                         CanonicalSensorRig::Ptr sensor_rig)
    : parameters_(parameters),
      sensor_rig_(sensor_rig),
      camera_(sensor_rig->cannonicalCamera()),
      imu_params_(
          dyno::ImuFrontend::makeCombinedParams(sensor_rig->getImuParams())),
      frontend_(parameters.frontend, parameters.debug, camera_),
      estimator_(camera_),
      frontend_viz_(estimator_),
      frontend_viz_data_queue_(kVizMaxQueueSize)

{
  // TODO: set some params for frontend!

  auto& vio_estimator = estimator_.vioEstimator();
  if (sensor_rig_->imuEnabled()) {
    const dyno::ImuCalibration imu_calibration = sensor_rig_->getImuParams();
    vio_estimator.addImu(imu_params_,
                         ImuError::Bias(imu_calibration.init_accel_bias,
                                        imu_calibration.init_gyro_bias));
    estimator_.fullGraph().enableImu();
  }

  if (parameters_.estimator.enforce_realtime) {
    vio_estimator.setOptimisationTimeLimit(
        parameters_.estimator.realtime_time_limit,
        parameters_.estimator.realtime_static_min_iterations);
  }

  // fill diagnostics
  diagnostics_->using_imu = sensor_rig_->imuEnabled();
  diagnostics_->enforcing_realtime = parameters_.estimator.enforce_realtime;
  diagnostics_->realtime_time_limit =
      parameters_.estimator.realtime_time_limit * 1000.0;
  diagnostics_->using_full_graph = parameters_.debug.use_fullgraph;
  diagnostics_->estimating_do = parameters_.debug.estimate_dynamic_objects;
  diagnostics_->num_frames_processed = 0;

  // start viz thread
  frontend_viz_thread_ = std::thread(&DynamicSlam::visualisationLoop, this);
}

DynamicSlam::~DynamicSlam() {
  LOG(INFO) << "Shutting down DynamicSlam";
  shutdownThreads();
}

StateEstimate::Ptr DynamicSlam::spinOnce(
    dyno::VIFrontendInput::ConstPtr input) {
  LOG(INFO) << "DynamicSlam::spinOnce " << input->getFrameId();
  const auto t1 = dyno::utils::Timer::tic();
  dyno::utils::ChronoTimingStats spin_t("slam.spin");

  const dyno::FrameId frame_id = input->getFrameId();
  const dyno::Timestamp timestamp = input->getTimestamp();

  dyno::ImageContainer::Ptr image_container = input->image_container_;
  FeatureBlockContainer* features_ptr{nullptr};
  dyno::ObjectDetectionResult object_detection;

  // If no messages are provided just init with an empty vector
  // this is the equivalenent of having no measurements
  const dyno::ImuMeasurements imu_measurements =
      input->imu_measurements.value_or(dyno::ImuMeasurements{});

  if (first_frame_) {
    dyno::utils::ChronoTimingStats detect_t("slam.detect_and_track");
    frontend_.detectAndTrack(features_ptr, object_detection, image_container,
                             gtsam::Rot3::Identity());
    CHECK_NOTNULL(features_ptr);
    diagnostics_->tickDetectAndTrack(detect_t.stop());
    FeatureBlockContainer& features = *features_ptr;

    FeatureBlockGeometryMap geometries;
    GeometryUpdater(camera_, *image_container, features).calcPoints(geometries);

    for (const auto& [object_id, geometry] : geometries) {
      if (object_id > background_label) {
        DoFrame::Ptr frame =
            std::make_shared<DoFrame>(frame_id, timestamp, object_id);
        frame->fill(geometry, features);

        auto& do_estimator = estimator_.allocateDoEstimator(object_id);
        DoStager(do_estimator, frame_id).initaliseFrame(frame);

        if (parameters_.estimator.enforce_realtime) {
          do_estimator.setOptimisationTimeLimit(
              parameters_.estimator.realtime_time_limit,
              parameters_.estimator.realtime_dynamic_min_iterations);
        }

      } else {
        ViFrame::Ptr vi_frame = std::make_shared<ViFrame>(frame_id, timestamp);
        vi_frame->fill(geometry, features);

        // initial camera pose (opencv coordinate convention);
        // NOT for dataset data as we assume that we are already algined to the
        // world-frame with the ground truth
        gtsam::Pose3 T_WS;
        if (sensor_rig_->imuEnabled() &&
            parameters_.frontend.attempt_initial_pose_alignment) {
          // align with the world frame (OpenCV convention, y-down) using
          // accelerometer measurements
          bool success = initPoseImu(imu_measurements, T_WS);
          CHECK(success)
              << "pose could not be initalized from imu measurements.";
          LOG(INFO) << "Init from IMU measurement!";
          (void)(success);
        } else {
          T_WS = gtsam::Pose3::Identity();
        }
        // the IMU gravity (n_gravity, in W) should agree with the initial
        // camera pose. When aligned, the measured gravity lies along W's up
        // axis, so this reports whether n_gravity agrees with the W definition;
        // for datasets (W = first camera frame) it checks the level assumption
        if (sensor_rig_->imuEnabled()) {
          checkInitialGravity(imu_measurements, T_WS);
        }

        VioGraphEstimator& vio_estimator = estimator_.vioEstimator();
        VioStager vio_stager(vio_estimator, frame_id);
        vio_stager.initaliseState(vi_frame, T_WS);
        // first frame must be keyframe
        // measurements SHOULD get added in the solveVisualOdometry step
        // after outlier rejection
        vio_stager.setKeyframe();
        // the first keyframe enters the full graph like any other (its
        // measurements are added at the next frame)
        if (parameters_.debug.use_fullgraph) {
          vio_stager.commit(estimator_.fullGraph());
        }
      }
    }

    first_frame_ = false;

    PublicationData::Ptr publication_data = std::make_shared<PublicationData>();
    publication_data->frame_id = frame_id;
    publication_data->timestamp = timestamp;
    publication_data->updated_states.vo.push_back(frame_id);
    pushPublicationDataToQueue(publication_data);

    return nullptr;
  }

  VioGraphEstimator& vio_estimator = estimator_.vioEstimator();
  // propogate the next pose from the most recent state using IMU or constant
  // velocity
  const VioMotionPropagation vio_propagation = Frontend::predictFromMotion(
      frame_id, timestamp, vio_estimator, imu_measurements);
  if (!vio_propagation.success) {
    LOG(FATAL) << "No IMU data and could not "
                  "successfully progate motion!";
  }
  VLOG(30) << "Done motion propogation with source: " << vio_propagation.source;
  // forward rotation prediction using either constant motion or IMU.
  // deltaXij() is the motion of frame k expressed in k-1 (R_km1_k: maps
  // vectors in k into k-1); the keypoint warp needs the rotation that takes a
  // bearing observed at k-1 into frame k, i.e. its inverse R_k_km1
  const gtsam::Rot3 R_k_km1 =
      vio_propagation.relative_pose->deltaXij().rotation().inverse();

  // estimated object states, for a tracker that predicts its tracks in 3D
  const dyno::ObjectTrackingPrior tracking_prior = makeObjectTrackingPrior(
      frame_id, timestamp, vio_propagation.predicted_pv.pose);

  dyno::utils::ChronoTimingStats detect_t("slam.detect_and_track");
  frontend_.detectAndTrack(features_ptr, object_detection, image_container,
                           R_k_km1, tracking_prior);
  CHECK_NOTNULL(features_ptr);

  const double detect_and_tracking_time_ms = detect_t.stop();
  diagnostics_->tickDetectAndTrack(detect_and_tracking_time_ms);

  // Compute remaining optimisation time budget.
  const double optimisation_time_limit_s =
      std::max(0.01, parameters_.estimator.realtime_time_limit -
                         detect_and_tracking_time_ms / 1000.0);

  FeatureBlockContainer& features = *features_ptr;
  FeatureBlockGeometryMap geometries;
  GeometryUpdater(camera_, *image_container, features).calcPoints(geometries);

  struct ObjectContext {
    FeatureBlockGeometry* geometry;
    DoGraphEstimator* estimator;
    //! changes to the object's graph this frame (used only by its thread)
    std::shared_ptr<DoStager> stager;
  };

  std::vector<ObjectContext> object_contexts;
  // only include object ids here
  std::vector<ObjectId> object_ids;
  FeatureBlockGeometry* vo_geometry{nullptr};
  // make sure we have solvers for detected objects
  // what if we have not solved for the geometries (ie VO with no features but
  // we have IMU?)
  for (auto& [object_id, geometry] : geometries) {
    if (object_id > background_label &&
        parameters_.debug.estimate_dynamic_objects) {
      if (!estimator_.hasObjectEstimator(object_id)) {
        estimator_.allocateDoEstimator(object_id);
      }

      auto& do_estimator = estimator_.doEstimator(object_id);
      if (parameters_.estimator.enforce_realtime) {
        do_estimator.setOptimisationTimeLimit(
            optimisation_time_limit_s,
            parameters_.estimator.realtime_dynamic_min_iterations);
      }

      ObjectContext context;
      context.geometry = CHECK_NOTNULL(&geometry);
      context.estimator = CHECK_NOTNULL(&do_estimator);
      context.stager = std::make_shared<DoStager>(do_estimator, frame_id);
      object_contexts.push_back(context);
      object_ids.push_back(object_id);

    } else if (object_id == background_label) {
      if (parameters_.estimator.enforce_realtime) {
        auto& vo_estimator = estimator_.vioEstimator();
        vo_estimator.setOptimisationTimeLimit(
            optimisation_time_limit_s,
            parameters_.estimator.realtime_static_min_iterations);
      }
      vo_geometry = &geometry;
    }
  }

  // changes to the VIO graph this frame (used only by the VO thread, or here
  // when there is no VO)
  VioStager vio_stager(estimator_.vioEstimator(), frame_id);

  PublicationData::Ptr publication_data =
      std::make_shared<PublicationData>(frame_id, timestamp);
  std::vector<dyno::FrameId>& updated_vo_states =
      publication_data->updated_states.vo;

  // setup context to write visual odometry into this alue
  gtsam::Pose3 X_W_k;
  AyncVO async_context;
  async_context.vo = &X_W_k;
  CHECK_NOTNULL(async_context.vo);

  bool run_vo{true};
  bool vo_success{false};

  // handle the case we have no VO geometry but we have IMU
  if (!vo_geometry) {
    ViFrame::Ptr vi_frame = std::make_shared<ViFrame>(frame_id, timestamp);
    // No VO: the frame's relative pose is the predicted one
    vi_frame->setRelativePose(vio_propagation.relative_pose);
    vi_frame->setImuError(vio_propagation.imu_error);

    // TODO: in this failure case its probbaly better we dont add it as a state
    //  but instead init it as a frame
    //  1. This means that the logic in predictFromMotion which checks the last
    //  valid state
    //     will work because the last valid state was one we had correspondances
    //     for
    //  2. The logic is more sound beciase we should only have states poses we
    //  have tracks for I guess we could get around this by changing it to like
    //  "last optimized state" becuase we check for covisability but this
    //  becomes rahter convoluted....
    // TODO: NO! becuase we need all states for example so the IMU is always
    // between the last image and the current image
    //  I guess we could merge IMU error terms if we dont have a valid solve so
    //  the last state is still the last state we had correspondences in! new
    //  points should get created then as there will be 0% overlap with the last
    //  keyframe! but basically if we dont add states for each frame we then
    //  need to accumulate IMU error terms becuase ImuMeasurements should
    //  correspond to k-1 to k Todo this we would then also need to propogate
    //  using the RelativePoseError term which we could do, arguably.. in
    //  practive we probably dont need to bother for the PhD and for the
    //  datasets we will test.
    vio_stager.initaliseState(vi_frame, vio_propagation.predicted_pv);
    run_vo = false;
    vo_success = true;
    // still try and solve for objects, just immedidately by pass the waiting on
    // the mutex since we have odometry by IMU propagation!
    async_context.vo_ready = true;
    async_context.vo_valid = true;
  }

  const size_t num_objects = object_ids.size();
  std::vector<uchar> do_solve_success(num_objects, 0);
  std::vector<std::vector<FrameId>> updated_object_frames(num_objects);
  std::vector<std::vector<TrackletId>> object_correspondences(num_objects);

  std::vector<TrackletId> vo_correspondences;
  std::optional<VioMapMatchingResult> map_matching;
  dyno::utils::ChronoTimingStats solve_t("slam.solve");
  tbb::task_group group;
  if (run_vo) {
    group.run([&] {
      dyno::utils::ChronoTimingStats vo_t("slam.vo");
      VioGraphEstimator& vio_estimator = estimator_.vioEstimator();
      frontend_.solveVisualOdometry(
          vio_estimator, vio_stager, features, *vo_geometry, async_context,
          updated_vo_states, vo_correspondences, vo_success, *image_container,
          vio_propagation, map_matching);
    });
  }

  dyno::utils::ChronoTimingStats doo_t("slam.doo");
  for (size_t i = 0; i < num_objects; i++) {
    group.run([&, i] {
      ObjectId object_id = object_ids[i];
      ObjectContext object_context = object_contexts[i];
      uchar& solve_success = do_solve_success.at(i);

      std::vector<FrameId>& updated_frames = updated_object_frames.at(i);
      std::vector<TrackletId>& correspondences = object_correspondences.at(i);
      frontend_.solveObjectOdometry(
          object_id, vio_estimator, parameters_.estimator, *image_container,
          *object_context.estimator, *object_context.stager, features,
          *object_context.geometry, async_context, updated_frames,
          correspondences, solve_success);
    });
  }
  group.wait();
  doo_t.stop();
  diagnostics_->tickOdometries(solve_t.stop());

  std::vector<dyno::TemporalObjectId>& objects_with_update =
      publication_data->updated_states.objects;

  // tracking state information
  dyno::ViTrackingState& vi_tracking_state =
      publication_data->vi_tracking_state;
  vi_tracking_state.frame_id = frame_id;
  // TODO: quality etc

  std::vector<dyno::DoTrackingState>& do_tracking_states =
      publication_data->do_tracking_states;

  if (!vo_success) {
    throw dyno::DynosamException("Could not produce a VO Estimate for frame " +
                                 dyno::to_string(frame_id));
  }

  VioGraphEstimator& estimator = estimator_.vioEstimator();
  vi_tracking_state.is_keyframe = estimator.isKeyframe(frame_id);
  // prune keyframes, then (only with map matching) choose the next
  // keyframe's support views
  estimator.pruneKeyframes(parameters_.estimator.num_static_keyframes);
  if (parameters_.debug.enable_vio_matching) {
    estimator.selectSupportViews(
        parameters_.estimator.num_recent_keyframes,
        parameters_.debug.vio_matching_spatial_support_views);
  }

  // hand this frame's changes to the full graph (single-threaded: all solves
  // have finished)
  if (parameters_.debug.use_fullgraph) {
    vio_stager.commit(estimator_.fullGraph());
    for (const ObjectContext& object_context : object_contexts) {
      object_context.stager->commit(estimator_.fullGraph());
    }
  }

  FrontendViz::Data::Ptr visualization_data =
      std::make_shared<FrontendViz::Data>();
  visualization_data->images = image_container;
  visualization_data->object_detection = object_detection;
  visualization_data->vi_tracks.frame = estimator.getFramePtr(frame_id);
  visualization_data->vi_tracks.correspondences = vo_correspondences;
  visualization_data->vi_tracks.measurements = vio_stager.measurements();
  visualization_data->vi_tracks.is_keyframe = vi_tracking_state.is_keyframe;
  // (read after the solves finished)
  visualization_data->vi_tracks.map_matching = map_matching;
  publication_data->map_matching = map_matching;

  for (size_t i = 0; i < num_objects; i++) {
    const ObjectId object_id = object_ids[i];
    LOG(INFO) << "j= " << object_id
              << " solve success= " << static_cast<int>(do_solve_success[i]);
    if (!do_solve_success[i]) {
      continue;
    }

    const ObjectContext object_context = object_contexts[i];
    const DoGraphEstimator& estimator = *object_context.estimator;

    const auto& updated_frames = updated_object_frames.at(i);
    for (FrameId k0 : updated_frames) {
      objects_with_update.emplace_back(k0, object_id);
    }

    do_tracking_states.emplace_back();
    do_tracking_states.back().frame_id = frame_id;
    do_tracking_states.back().object_id = object_id;
    do_tracking_states.back().keyframe_type =
        estimator.keyframeStatus(frame_id);

    auto& do_track_viz = visualization_data->do_tracks[object_id];
    do_track_viz.frame = estimator.getFramePtr(frame_id);
    do_track_viz.correspondences = object_correspondences.at(i);
    do_track_viz.is_keyframe = do_tracking_states.back().isKeyframe();
  }

  // full graph: never wait on its solve. First take a finished solve's
  // result, then start the next solve only if none is running (keyframes
  // committed meanwhile accumulate and go into that next solve). Syncing
  // first ensures every result is used before the next solve starts. A
  // failed solve throws here and stops the pipeline (gracefully)
  estimator_.rethrowFullGraphFailure();
  if (estimator_.updateAvaialbleFromFullGraph()) {
    LOG(INFO) << "Update availanble from full graph!";
    PublicationData::Ptr publication_data =
        std::make_shared<PublicationData>(frame_id, timestamp);
    publication_data->full_graph_sync = true;
    estimator_.synchroniseRealtimeAndFullGraph(
        publication_data->updated_states);
    pushPublicationDataToQueue(publication_data);
  }

  if (estimator_.needsFullGraphOptimisation() &&
      !estimator_.isRunningFullGraphOptimisation()) {
    LOG(INFO) << "Starting full graph optimisation";
    estimator_.startFullGraphOptimisation();
  }

  const auto t2 = dyno::utils::Timer::tic();
  visualization_data->dt = t2 - t1;  // chrono duration -> Timestamp (exact)

  frontend_viz_data_queue_.push(visualization_data);

  features.reduceToInliersInplace();

  pushPublicationDataToQueue(publication_data);

  diagnostics_->tickFrameProcessed(timestamp, spin_t.stop());

  return nullptr;
}

bool DynamicSlam::initPoseImu(const dyno::ImuMeasurements& imu_measurements,
                              gtsam::Pose3& T_WC) const {
  const size_t size = imu_measurements.size();

  if (size == 0) {
    return false;
  }

  const dyno::ImuAccGyrs& acc_gyrs = imu_measurements.acc_gyr_;
  // acceleration vector
  Eigen::Vector3d acc_I = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < size; i++) {
    acc_I += acc_gyrs.col(i).head<3>();
  }

  acc_I /= double(size);
  Eigen::Vector3d e_acc = acc_I.normalized();

  // "Up" in W. This defines the W frame (OpenCV convention, y down, so "up"
  // is -y) and is deliberately independent of the IMU calibration: n_gravity
  // (gravity in W, used by the IMU preintegration/BA) may differ, e.g. if the
  // IMU is not physically aligned; checkInitialGravity reports the difference
  const Eigen::Vector3d ez_W(0.0, -1.0, 0.0);

  gtsam::Pose3 T_WI = gtsam::Pose3::Identity();
  Eigen::Matrix<double, 6, 1> poseIncrement;
  poseIncrement.tail<3>() = Eigen::Vector3d::Zero();
  poseIncrement.head<3>() = ez_W.cross(e_acc).normalized();
  double angle = std::acos(ez_W.transpose() * e_acc);
  poseIncrement.head<3>() *= angle;

  T_WI = T_WI.expmap(-poseIncrement);

  // This composes the aligned IMU pose with the camera-to-IMU transform.
  const gtsam::Pose3& T_CI = sensor_rig_->getImuParams().T_CI;

  T_WC = T_WI * T_CI.inverse();
  return true;
}

void DynamicSlam::checkInitialGravity(
    const dyno::ImuMeasurements& imu_measurements,
    const gtsam::Pose3& T_WC) const {
  const size_t size = imu_measurements.size();
  if (size == 0) {
    LOG(WARNING) << "No IMU measurements at the first frame: cannot check "
                    "gravity against the initial camera pose";
    return;
  }

  // mean specific force in the IMU frame, rotated into W
  Eigen::Vector3d acc_I = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < size; i++) {
    acc_I += imu_measurements.acc_gyr_.col(i).head<3>();
  }
  acc_I /= double(size);
  const dyno::ImuCalibration imu_calibration = sensor_rig_->getImuParams();
  const Eigen::Vector3d acc_W =
      T_WC.rotation() * (imu_calibration.T_CI.rotation() * acc_I);

  // at rest the specific force points opposite to gravity
  const Eigen::Vector3d up_W = -imu_calibration.n_gravity.normalized();
  const double angle_deg =
      std::acos(std::clamp(acc_W.normalized().dot(up_W), -1.0, 1.0)) * 180.0 /
      M_PI;

  constexpr double kMaxGravityAngleDeg = 2.0;
  if (angle_deg > kMaxGravityAngleDeg) {
    LOG(WARNING) << "IMU gravity disagrees with the initial camera pose by "
                 << angle_deg << " deg (mean accelerometer in W "
                 << acc_W.transpose() << ", n_gravity "
                 << imu_calibration.n_gravity.transpose()
                 << "), so IMU prediction/factors will see a gravity error. "
                    "Without initial alignment (datasets) W is the first "
                    "camera frame: is the sensor static and level there?";
  } else {
    LOG(INFO) << "IMU gravity agrees with the initial camera pose to "
              << angle_deg << " deg";
  }
}

dyno::ObjectTrackingPrior DynamicSlam::makeObjectTrackingPrior(
    dyno::FrameId frame_id, dyno::Timestamp timestamp,
    const gtsam::Pose3& X_W_k) const {
  dyno::ObjectTrackingPrior prior;
  prior.frame_id = frame_id;
  prior.timestamp = timestamp;
  prior.X_W_k = X_W_k;
  if (FLAGS_object_tracker != "byte3d" &&
      FLAGS_object_tracker != "factor_graph" &&
      FLAGS_object_tracker != "factor_graph_dynamics") {
    return prior;
  }

  dyno::utils::ChronoTimingStats prior_t("slam.object_tracking_prior");
  for (const dyno::ObjectId object_id : estimator_.getObjectIds()) {
    // the object's last state, if recent
    const DoGraphEstimator& do_estimator = estimator_.doEstimator(object_id);
    if (do_estimator.numStates() == 0) continue;
    const dyno::FrameId last_frame = do_estimator.currentFrameId();
    if (static_cast<size_t>(frame_id) - static_cast<size_t>(last_frame) >
        static_cast<size_t>(FLAGS_byte3d_max_prior_age)) {
      continue;
    }

    // its pose and body velocity there (none at an anchor keyframe),
    // differenced over several states to average out pose noise
    const dyno::TemporalObjectId id(last_frame, object_id);
    Velocity3 velocity_L;
    if (!estimator_.getDoBodyVelocity(
            id, velocity_L,
            static_cast<size_t>(
                std::max(1, FLAGS_object_prior_velocity_span)))) {
      continue;
    }

    dyno::ObjectTrackingPrior::Object object;
    object.L_W = estimator_.getDoPose(id);
    object.timestamp = do_estimator.getTimestamp(last_frame);
    object.twist_L = velocity_L.twist();
    object.X_W = estimator_.getVioPose(last_frame);
    estimator_.getDoMap(object_id, object.m_L);
    prior.objects.emplace(object_id, std::move(object));
  }
  return prior;
}

void DynamicSlam::shutdownThreads() {
  is_shutdown_ = true;

  // shutdown queues first
  frontend_viz_data_queue_.shutdown();

  // TODO: force asynchronous backend to also shutdown!

  if (frontend_viz_thread_.joinable()) {
    frontend_viz_thread_.join();
  }
}

void DynamicSlam::visualisationLoop() {
  while (!is_shutdown_) {
    FrontendViz::Data::Ptr viz_data;
    if (frontend_viz_data_queue_.popBlocking(viz_data)) {
      cv::Mat viz = frontend_viz_.draw(viz_data);
      pushImageToDisplayQueue("Tracks", viz);
    }
  }
}

}  // namespace dyno2
