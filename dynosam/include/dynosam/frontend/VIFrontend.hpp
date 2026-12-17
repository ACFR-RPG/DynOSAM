#pragma once

#include "dynosam/common/DynoState.hpp"
#include "dynosam/common/RealtimeOutput.hpp"
#include "dynosam/common/SensorModels.hpp"
#include "dynosam/common/StructuredContainers.hpp"
#include "dynosam/common/Types.hpp"
#include "dynosam/frontend/solvers/OpticalFlowAndPoseSolver.hpp"
#include "dynosam/frontend/solvers/PnPRansac.hpp"
#include "dynosam/frontend/vision/FeatureTracker.hpp"
#include "dynosam/frontend/vision/VisionTools.hpp"
#include "dynosam/pipeline/PipelineParams.hpp"
#include "dynosam_common/ModuleBase.hpp"
#include "dynosam_common/Trajectories.hpp"
#include "dynosam_common/utils/Variant.hpp"
#include "dynosam_core/TrackingState.hpp"
#include "dynosam_sensors/ImuFrontend.hpp"
#include "dynosam_sensors/RGBDCamera.hpp"
#include "dynosam_sensors/VIFrontendInput.hpp"

namespace dyno {

struct InvalidImageContainerException : public DynosamException {
  InvalidImageContainerException(const ImageContainer& container,
                                 const std::string& what)
      : DynosamException("Image container with config: " +
                         container.toString() + "\n was invalid - " + what) {}
};

class VIFrontendLogger : public EstimationModuleLogger {
 public:
  DYNO_POINTER_TYPEDEFS(VIFrontendLogger)
  VIFrontendLogger(const std::string& logger_name = "frontend");
  virtual ~VIFrontendLogger();

  void logTrackingLengthHistogram(const Frame::Ptr frame);

 private:
  std::string tracking_length_hist_file_name_;
  json tracklet_length_json_;
};

class Frontend : public ModuleBase<VIFrontendInput, RealtimeOutput> {
 public:
  using Base = ModuleBase<VIFrontendInput, RealtimeOutput>;

  DYNO_POINTER_TYPEDEFS(Frontend)
  Frontend(const std::string& name, const DynoParams& params,
           ImageDisplayQueue* display_queue,
           const SharedGroundTruth& shared_ground_truth);
  virtual ~Frontend() = default;

  inline const FrontendParams& frontendParams() const {
    return dyno_params_.frontend_params_;
  }

 protected:
  bool pushImageToDisplayQueue(const std::string& wname, const cv::Mat& image);

  void logRealTimeOutput(const RealtimeOutput::Ptr& output);

 protected:
  virtual void validateInput(const VIFrontendInput::ConstPtr& input) const;

  const DynoParams dyno_params_;
  ImageDisplayQueue* display_queue_;
  const SharedGroundTruth shared_ground_truth_;

  VIFrontendLogger::UniquePtr logger_;
};

class VIFrontend : public Frontend {
 public:
  DYNO_POINTER_TYPEDEFS(VIFrontend)
  VIFrontend(const std::string& name, const DynoParams& params,
             Camera::Ptr camera, ImageDisplayQueue* display_queue,
             const SharedGroundTruth& shared_ground_truth);
  virtual ~VIFrontend() = default;

 protected:
  Frame::Ptr featureTrack(const VIFrontendInput::ConstPtr input,
                          std::optional<gtsam::Rot3> R_km1_k = std::nullopt);

  std::optional<gtsam::NavState> tryPropogateImu(
      const VIFrontendInput::ConstPtr input,
      const gtsam::NavState& nav_state_lIMU, PimPtr& pim_out);

  bool stereoMatch(Frame::Ptr frame);
  bool stereoMatch(Frame::Ptr frame, const TrackletIds& tracklets_to_match);

  // bool tryStereoMatchStaticFeatures(Frame::Ptr frame,
  //                                   const ImageContainer::Ptr
  //                                   image_container, FeaturePtrs&
  //                                   stereo_features_out);

  // TODO: add back object poses?
  void fillDebugImagery(DebugImagery& debug_imagery, const Frame::Ptr& frame_k,
                        const Frame::Ptr& frame_km1) const;

  using CameraMeasurementsByObject =
      gtsam::FastMap<ObjectId, CameraMeasurementStatusVector>;

  /* Helper function to define compile dispatch for
   * CameraMeasurementStatusVector insertion  */
  static inline void insertMeasurement(CameraMeasurementStatusVector& container,
                                       CameraMeasurementStatus&& measurement,
                                       ObjectId /*object_id*/) {
    container.push_back(std::move(measurement));
  }

  /* Helper function to define compile dispatch for CameraMeasurementsByObject
   * insertion  */
  static inline void insertMeasurement(CameraMeasurementsByObject& container,
                                       CameraMeasurementStatus&& measurement,
                                       ObjectId object_id) {
    container[object_id].push_back(std::move(measurement));
  }

  /**
   * @brief Fill measurements based on FeatureContainer iterator.
   *
   * Measurements must either be CameraMeasurementStatusVector or
   * CameraMeasurementsByObject.
   *
   * @tparam MeasurementContainer
   * @tparam FeatureContainer
   * @tparam Predicate
   * @param measurements
   * @param it
   * @param frame_id
   * @param timestamp
   * @param pixel_sigmas
   * @param depth_sigma
   * @param landmarks
   * @return size_t
   */
  template <typename MeasurementContainer, typename FeatureContainer,
            typename Predicate>
  size_t fillMeasurementsFromFeatureIterator(
      MeasurementContainer& measurements,
      internal::FilterView<FeatureContainer, Predicate> it, FrameId frame_id,
      Timestamp timestamp, const gtsam::Vector2& pixel_sigmas,
      double depth_sigma, StatusLandmarkVector* landmarks = nullptr) const {
    size_t num_added = 0;
    size_t count = 0;

    // Isotropic depth sigmas
    gtsam::Vector3 depth_sigmas;
    depth_sigmas << depth_sigma, depth_sigma, depth_sigma;

    for (const Feature::Ptr& f : it) {
      CHECK_NOTNULL(f);
      const TrackletId tracklet_id = f->trackletId();
      const Keypoint& kp = f->keypoint();
      const ObjectId object_id = f->objectId();
      CHECK_EQ(f->objectId(), object_id);
      CHECK_EQ(f->frameId(), frame_id);
      CHECK(Feature::IsUsable(f));
      count++;

      MeasurementWithCovariance<Keypoint> kp_measurement =
          MeasurementWithCovariance<Keypoint>::FromSigmas(kp, pixel_sigmas);
      CameraMeasurement camera_measurement(kp_measurement);

      // This can come from either stereo or rgbd
      if (f->hasDepth()) {
        // MeasurementWithCovariance<Landmark> landmark_measurement(
        //     // assume sigma_u and sigma_v are identical
        //     vision_tools::backProjectAndCovariance(
        //         *f, camera, pixel_sigmas(0), depth_sigma));
        // camera_measurement.landmark(landmark_measurement);
        Landmark landmark;
        rgbd_camera_->backProject(kp, f->depth(), &landmark);

        MeasurementWithCovariance<Landmark> landmark_measurement =
            MeasurementWithCovariance<Landmark>::FromSigmas(landmark,
                                                            depth_sigmas);
        camera_measurement.landmark(landmark_measurement);

        if (landmarks) {
          landmarks->push_back(LandmarkStatus(landmark_measurement, frame_id,
                                              timestamp, tracklet_id, object_id,
                                              ReferenceFrame::LOCAL));
        }
      }

      if (f->hasRightKeypoint()) {
        CHECK(f->hasDepth()) << "Right keypoint set for feature but no depth!";
        MeasurementWithCovariance<Keypoint> right_kp_measurement =
            MeasurementWithCovariance<Keypoint>::FromSigmas(f->rightKeypoint(),
                                                            pixel_sigmas);
        camera_measurement.rightKeypoint(right_kp_measurement);
      }
      // no right keypoint and has rgbd camera and has depth, project
      // keypoint into right camera
      else if (rgbd_camera_ && f->hasDepth()) {
        const auto [right_projection_result, _] =
            vision_tools::getStereo(f, rgbd_camera_);
        if (!right_projection_result) {
          // TODO: for now mark as outlier and ignore point
          f->markOutlier();
          continue;
        }

        CHECK(f->hasRightKeypoint());
        MeasurementWithCovariance<Keypoint> right_kp_measurement =
            MeasurementWithCovariance<Keypoint>::FromSigmas(f->rightKeypoint(),
                                                            pixel_sigmas);
        camera_measurement.rightKeypoint(right_kp_measurement);
      }

      if (f->keypointType() == KeyPointType::STATIC) {
        CHECK_EQ(object_id, background_label);
      } else {
        CHECK_NE(object_id, background_label);
      }

      CameraMeasurementStatus measurement_status(
          camera_measurement, frame_id, timestamp, tracklet_id, object_id,
          ReferenceFrame::LOCAL);

      // compile time dispatch for measurements based on templated type
      insertMeasurement(measurements, std::move(measurement_status), object_id);

      num_added++;
    }

    return num_added;
  }

 protected:
  Camera::Ptr camera_;

  //! PnpRansac solver for ego-motion
  PnPRansacSolver pnp_ransac_;
  FeatureTracker tracker_;
  //! OpticalFlowAndPoseSolver for ego-motion refinement
  OpticalFlowAndPoseSolver<Camera::CalibrationType> optical_flow_pose_solver_;

  ImuFrontend imu_frontend_;
  gtsam::imuBias::ConstantBias imu_bias_;

  //! Cached rgbd-camera
  std::shared_ptr<RGBDCamera> rgbd_camera_;

  //! Cached sigmas for static feature measurements
  double static_point_sigma_{0};
  gtsam::Vector2 static_pixel_sigmas_;
  //! Cached sigmas for dynamic feature measurements
  double dynamic_point_sigma_{0};
  gtsam::Vector2 dynamic_pixel_sigmas_;
};

}  // namespace dyno
