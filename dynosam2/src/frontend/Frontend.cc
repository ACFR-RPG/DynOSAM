#include "dynosam2/frontend/Frontend.hpp"

#include <gflags/gflags.h>
#include <gtsam/geometry/CameraSet.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <filesystem>
#include <numeric>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/xfeatures2d.hpp>
#include <opengv/absolute_pose/CentralAbsoluteAdapter.hpp>
#include <opengv/absolute_pose/methods.hpp>
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/absolute_pose/AbsolutePoseSacProblem.hpp>
#include <random>

#include "dynosam2/estimator/ImuError.hpp"
#include "dynosam2/frontend/FlowRefinement.hpp"
#include "dynosam2/frontend/GeometryUpdater.hpp"
#include "dynosam2/frontend/MatchingAdaptor.hpp"
#include "dynosam2/frontend/Utils.hpp"
#include "dynosam_common/anms/anms/nanoflann.hpp"
#include "dynosam_common/utils/Numerical.hpp"
#include "dynosam_common/utils/TimingStats.hpp"
#include "dynosam_core/PointCloudProcess.hpp"
#include "dynosam_cv/CvUtils.hpp"

DECLARE_int32(vio_map_matching);
DECLARE_bool(vio_map_matching_debug_images);
DECLARE_string(vio_map_matching_descriptor);
DECLARE_string(output_path);

namespace dyno2 {

static double computeOpenGvRansacThreshold(const double repr_error,
                                           dyno::Camera::Ptr camera) {
  const auto& camera_params = camera->getParams();
  const double fx = camera_params.fx();
  const double fy = camera_params.fy();

  const double avg_focal_length = 0.5 * static_cast<double>(fx + fy);
  double ransac_threshold_3d2d =
      1.0 - std::cos(std::atan(std::sqrt(2.0) * repr_error / avg_focal_length));
  return ransac_threshold_3d2d;
}

Frontend::Frontend(const FrontendParameters& parameters,
                   dyno::Camera::Ptr camera)
    : camera_(camera),
      feature_tracker_(parameters, camera),
      vio_ransac_threshold_3d_2d_(computeOpenGvRansacThreshold(2.0, camera)),
      // arbitrary (2.5x the P3P threshold)
      known_rotation_threshold_3d_2d_(
          computeOpenGvRansacThreshold(5.0, camera)),
      do_ransac_threshold_3d_2d_(computeOpenGvRansacThreshold(2.0, camera)) {
  if (FLAGS_vio_map_matching_descriptor == "brief") {
    describer_ = cv::xfeatures2d::BriefDescriptorExtractor::create();
  } else {
    CHECK_EQ(FLAGS_vio_map_matching_descriptor, "brisk");
    describer_ = cv::BRISK::create();
  }
}

void Frontend::detectAndTrack(FeatureBlockContainer*& features_out,
                              dyno::ObjectDetectionResult& object_detection_out,
                              dyno::ImageContainer::Ptr container_in_out,
                              const gtsam::Rot3& R_k_km1) {
  // TODO: I think track should take a real value R and not an optional!
  auto tracking_result = feature_tracker_.track(container_in_out, R_k_km1);
  features_out = tracking_result.featues;
  CHECK_NOTNULL(features_out);
  object_detection_out = tracking_result.object_detection;
}

void Frontend::solveVisualOdometry(
    VioGraphEstimator& estimator, FeatureBlockContainer& features,
    FeatureBlockGeometry& geometry, AyncVO& async_context,
    std::vector<FrameId>& frames_updated,
    std::vector<KeypointIdentifier>& new_measurements,
    std::vector<TrackletId>& correspondences, bool& success,
    const ImageContainer& image_container,
    const VioMotionPropagation& T_k_km1_propagated) {
  dyno::utils::ChronoTimingStats vo_t("frontend.vo");

  CHECK(T_k_km1_propagated.success);

  const FrameId frame_id = image_container.frameId();
  const Timestamp timestamp = image_container.timestamp();

  // previous frame as the refernece fmrae
  // the estimator does not yet have a solution for the current frame
  // and therefore we need to initalise form the previous frame
  const FrameId previous_frame_id = estimator.currentFrameId();
  VLOG(20) << "VIO tracking flow against frame k=" << previous_frame_id;
  // const ViFrame& vi_frame_previous = frames.at(previous_frame_id);
  const ViFrame::Ptr vi_frame_previous_ptr =
      estimator.getFramePtr(previous_frame_id);
  CHECK_NOTNULL(vi_frame_previous_ptr);
  const ViFrame& vi_frame_previous = *vi_frame_previous_ptr;

  CHECK_EQ(previous_frame_id, T_k_km1_propagated.relative_pose->from());

  // reference frame id
  // for now we expect this to be the k-1
  CHECK_EQ(previous_frame_id, frame_id - 1u);
  CHECK(estimator.poseExists(previous_frame_id));

  LandmarkMap previous_landmarks_C_prev;
  LandmarkMap previous_landmarks_C_map;
  // build local geometry from previous frame and use with PnP initially
  // this just seems WAY more stabls
  // observations in previous frame and in current

  const gtsam::Pose3& X_W_km1 = estimator.getPose(previous_frame_id);
  const gtsam::Pose3 X_W_km1_inv = X_W_km1.inverse();
  for (size_t i = 0; i < vi_frame_previous.ids.size(); i++) {
    // all previous landmarks or just ones in map?
    previous_landmarks_C_prev.setLandmark(vi_frame_previous.ids[i],
                                          vi_frame_previous.lmks_C[i]);

    if (estimator.landmarkExists(vi_frame_previous.ids[i])) {
      gtsam::Point3 m_C =
          X_W_km1_inv * estimator.getLandmark(vi_frame_previous.ids[i]);
      previous_landmarks_C_map.setLandmark(vi_frame_previous.ids[i], m_C);
    }
  }

  // VLOG(10) << "Prev landmarks from map: "
  //          << previous_landmarks_C_map.numLandmarks();
  // LandmarkMap previous_landmarks_C =
  //     (previous_landmarks_C_map.numLandmarks() > 30
  //          ? previous_landmarks_C_map
  //          : previous_landmarks_C_prev);
  // LOG(10) << "Prev landmarks from map: "
  //          << previous_landmarks_C_map.numLandmarks();
  LandmarkMap previous_landmarks_C = previous_landmarks_C_prev;

  FrameAbsoluteAdaptor adapter(camera_, geometry, previous_landmarks_C,
                               features);
  size_t num_matches = adapter.getNumberCorrespondences();
  LOG(INFO) << "Solving VO RANSAC with n matches:" << num_matches;

  // solve relative motion
  CHECK(async_context.vo);
  // relative motion from previous frame (j) to current frame (i)
  gtsam::Pose3 T_ij_pnp;
  std::vector<bool> inliers;
  // With an IMU, the rotation of the predicted relative pose (T_km1_k) is
  // used to reject outliers: only correspondences consistent with it (a
  // translation-only RANSAC) go to the P3P RANSAC, so points that do not move
  // with the camera (e.g. on a dynamic object that fills the view) cannot
  // pull the pose. The pose itself still comes from P3P, refined by
  // FlowRefinement below, and initialises the VIO state. If either RANSAC
  // fails, the state falls back to the predicted pose.
  std::optional<gtsam::Rot3> R_ij_known;
  if (T_k_km1_propagated.source == VioMotionPropagation::Source::IMU) {
    CHECK(T_k_km1_propagated.relative_pose);
    CHECK_EQ(T_k_km1_propagated.relative_pose->from(), previous_frame_id);
    R_ij_known = T_k_km1_propagated.relative_pose->deltaXij().rotation();
  }
  dyno::utils::ChronoTimingStats ransac_t("frontend.vo.ransac");
  const bool ransac_success = solve3d2dRansac(
      T_ij_pnp, inliers, adapter, vio_ransac_threshold_3d_2d_, 500, R_ij_known);
  ransac_t.stop();

  if (!ransac_success) {
    ViFrame::Ptr vi_frame = std::make_shared<ViFrame>(frame_id, timestamp);
    vi_frame->fill(geometry, features);
    // No VO: the frame's relative pose is the predicted one
    vi_frame->setRelativePose(T_k_km1_propagated.relative_pose);
    vi_frame->setImuError(T_k_km1_propagated.imu_error);

    estimator.initaliseStates(vi_frame, T_k_km1_propagated.predicted_pv);

    success = true;
    async_context.markReadyAndValidAndNotify(
        T_k_km1_propagated.predicted_pv.pose);

    LOG(WARNING) << "3D2D RANSAC failed for VO! k=" << frame_id
                 << " but state propogated via motion!";
    // LOG(INFO) << "Vel W " << T_k_km1_propagated.predicted_pv.velocity.linear;
    return;
  }

  CHECK_EQ(inliers.size(), num_matches);
  for (size_t k = 0; k < num_matches; k++) {
    if (!inliers[k]) {
      dyno::TrackletId i = adapter.trackletId(k);
      Index fc_index = geometry.getFeatureContainerIndex(i);
      CHECK_EQ(features.ids[fc_index], i);
      features.inlier[fc_index] = 0;
    }
  }

  // refine with flow

  dyno::Pose3Measurement T_ij;
  FlowRefinement(camera_, image_container, adapter).refine(T_ij_pnp, T_ij);
  // update geometry
  GeometryUpdater(camera_, image_container, features).updateGeometry(geometry);

  gtsam::Pose3 X_W = X_W_km1 * T_ij.measurement();
  ViFrame::Ptr vi_frame = std::make_shared<ViFrame>(frame_id, timestamp);
  vi_frame->fill(geometry, features);

  // TODO: test!
  //  if(T_k_km1_propagated.source == VioMotionPropagation::Source::IMU) {
  //    CHECK_EQ(T_k_km1_propagated.relative_motion_error->to(), frame_id);
  //    CHECK_EQ(T_k_km1_propagated.relative_motion_error->from(),
  //    previous_frame_id);
  //    vi_frame->setRelativePose(T_k_km1_propagated.relative_motion_error);
  //  }
  //  else {
  //     vi_frame->setRelativePose(std::make_shared<RelativePoseError>(
  //      T_ij, previous_frame_id, vi_frame->getFrameId()));
  //  }
  vi_frame->setRelativePose(std::make_shared<RelativePoseError>(
      T_ij, previous_frame_id, vi_frame->getFrameId()));
  vi_frame->setImuError(T_k_km1_propagated.imu_error);

  // initial velocity: the IMU prediction when available (a BA variable on the
  // IMU path), otherwise a finite difference of the poses
  if (T_k_km1_propagated.imu_error) {
    estimator.initaliseStates(vi_frame, X_W,
                              T_k_km1_propagated.predicted_pv.velocity);
  } else {
    estimator.initaliseStates(vi_frame, X_W);
  }

  LOG(INFO) << "Solved VO k= " << frame_id;
  async_context.markReadyAndValidAndNotify(X_W);

  // initalise estimator with new state (eventually maybe from VIO?)
  // we now have an initial pose
  std::vector<dyno::TrackletId> observation_ids;
  std::unordered_set<TrackletId> correspondences_set;
  observation_ids.reserve(adapter.getNumberCorrespondences());
  correspondences_set.reserve(adapter.getNumberCorrespondences());

  std::unordered_set<KeypointIdentifier> new_measurements_set;
  // Computed flow between tracked points. This is used to help determine if
  // there is a zero velocity update
  std::vector<double> flows;
  flows.reserve(adapter.getNumberCorrespondences());
  // add measurements for keypoints that were tracked and already initalised
  // this will help with the BA to get intermediate frame measurements
  for (size_t idx = 0; idx < adapter.getNumberCorrespondences(); idx++) {
    TrackletId id = adapter.trackletId(idx);
    if (adapter.isInlier(idx)) {
      // indicate point as well tracked
      // may or may not be in the map!
      correspondences_set.insert(id);
      flows.push_back(
          (adapter.keypoint(idx) - adapter.keypointPrev(idx)).norm());

      // add new measurements to BA as these points are well tracked and we
      // already
      //  have this as a map poing
      if (estimator.landmarkExists(id)) {
        observation_ids.push_back(id);
        new_measurements_set.emplace(frame_id, id, dyno::background_label);
      }
    }
  }

  const double median_flow = dyno::calculateMedian(flows);
  const bool zero_velocity_update = median_flow < 1.5;
  if (zero_velocity_update) {
    LOG(INFO) << "Zero velocity update found! Skipping adding new points!";
    frames_updated.push_back(frame_id);
    new_measurements.clear();
    correspondences = dyno::TrackletIds(correspondences_set.begin(),
                                        correspondences_set.end());
    success = true;
    return;
  }

  // all measurements are for the same frame use this function call which runs a
  // bit faster!
  estimator.addMeasurements(vi_frame, observation_ids);

  std::set<dyno::FrameId> frames_updated_set;
  frames_updated_set.insert(frame_id);

  if (!vi_tracking_condition_.is_initalized) {
    // as this is the first initalised frame, now also add the previous
    // measurements
    estimator.addMeasurements(vi_frame_previous_ptr, observation_ids);
    vi_tracking_condition_.is_initalized = true;
    LOG(INFO) << "Initialized VI Map!";
    frames_updated_set.insert(vi_frame_previous_ptr->getFrameId());
  }

  vi_frame->setImages(image_container);
  // (forced on the frame after a map matching test drop, and suppressed on
  // the frame of the drop)
  const bool should_be_keyframe =
      (shouldBeViKeyFrame(estimator, vi_frame) && !isDropFrame(frame_id)) ||
      isDropTestFrame(frame_id);
  if (should_be_keyframe) {
    // Descriptor matching against the previous keyframe's landmarks, to
    // re-associate tracks that optical flow lost (before triangulation, so
    // a merged track is not triangulated as a new landmark)
    if (FLAGS_vio_map_matching > 0) {
      vi_frame->describe(describer_);
      std::unordered_map<dyno::TrackletId, dyno::TrackletId> merged_lmks;
      matchToVioMap(estimator, image_container, vi_frame,
                    FLAGS_vio_map_matching > 1, merged_lmks);
      applyMapMatchMerges(estimator, vi_frame, merged_lmks, features, geometry,
                          correspondences_set, new_measurements_set);
    }

    // initlaise new points in the map by attempting to triangulate points
    // at all active keyframes
    const size_t init_triangulation =
        temporalVioTriangultion(estimator, vi_frame, new_measurements_set);
    (void)(init_triangulation);
    // LOG(INFO) << "Init triangulation: " << init_triangulation;
    LOG(INFO) << "Made VIO keyframe k=" << frame_id;
    estimator.setKeyframe(frame_id, true);
  }

  if (estimator.keyFrames().size() > 2) {
    std::vector<TrackletId> outliers;
    // we need images at this point in the vi_frame
    estimator.removeOutliers(vi_frame, outliers);

    VLOG(20) << "VIO removed " << outliers.size() << " map outliers";
    for (dyno::TrackletId tid : outliers) {
      new_measurements_set.erase(
          dyno::KeypointIdentifier(frame_id, tid, dyno::background_label));

      Index fc_index = geometry.getFeatureContainerIndex(tid);
      CHECK_EQ(features.ids[fc_index], tid);
      features.inlier[fc_index] = 0;
    }

    utils::ChronoTimingStats timer_t("frontend.vo.refine_map");
    std::vector<FrameId> frames_affected;
    if (should_be_keyframe) {
      // optimize with structure
      estimator.optimize(frame_id, frames_affected, false);
    } else {
      // optimize only states
      estimator.optimize(frame_id, frames_affected, true);
      // if this frame is not a keyframe we can release the image memory here
      // since we will not use it again they keyframe image memory will be
      // cleaned during pruning
      vi_frame->releaseImages();
    }

    for (FrameId frame_id : frames_affected) {
      frames_updated_set.insert(frame_id);
    }
  }

  frames_updated = std::vector<dyno::FrameId>(frames_updated_set.begin(),
                                              frames_updated_set.end());
  correspondences =
      dyno::TrackletIds(correspondences_set.begin(), correspondences_set.end());
  new_measurements = std::vector<KeypointIdentifier>(
      new_measurements_set.begin(), new_measurements_set.end());

  success = true;
}

void Frontend::solveObjectOdometry(
    ObjectId object_id, const VioGraphEstimator& vo_estimator,
    const EstimationParameters& params, const ImageContainer& image_container,
    DoGraphEstimator& estimator, FeatureBlockContainer& features,
    FeatureBlockGeometry& geometry, AyncVO& async_context,
    std::vector<FrameId>& frames_updated,
    std::vector<TrackletId>& correspondences, uchar& success) {
  const FrameId frame_id = image_container.frameId();
  const Timestamp timestamp = image_container.timestamp();
  const FrameId previous_frame_id = frame_id - 1u;

  DoFrame::Ptr do_frame_i = estimator.getFramePtr(previous_frame_id);
  // for now reeject if not in previous frame
  if (!do_frame_i) {
    DoFrame::Ptr frame =
        std::make_shared<DoFrame>(frame_id, timestamp, object_id);
    frame->fill(geometry, features);
    estimator.initaliseFrame(frame);
    success = false;
    return;
  }

  LandmarkMap previous_landmarks_C;
  previous_landmarks_C.reserveLandmarks(do_frame_i->numKeypoints());
  for (size_t i = 0; i < do_frame_i->numKeypoints(); i++) {
    // all previous landmarks or just ones in map?
    previous_landmarks_C.setLandmark(do_frame_i->ids[i], do_frame_i->lmks_C[i]);
  }

  FrameAbsoluteAdaptor adapter(camera_, geometry, previous_landmarks_C,
                               features);
  size_t num_matches = adapter.getNumberCorrespondences();
  LOG(INFO) << "Solving doo j= " << object_id << " # matches= " << num_matches;

  gtsam::Pose3 G_i_ij_inv_pnp;
  std::vector<bool> inliers;
  bool ransac_success = solve3d2dRansac(G_i_ij_inv_pnp, inliers, adapter,
                                        do_ransac_threshold_3d_2d_, 100);

  if (!ransac_success) {
    LOG(WARNING) << "3D2D RANSAC failed for DOO j=" << object_id;
    DoFrame::Ptr frame =
        std::make_shared<DoFrame>(frame_id, timestamp, object_id);
    // still have to fill frame
    frame->fill(geometry, features);
    estimator.initaliseFrame(frame);
    success = 0;
    return;
  }

  CHECK_EQ(inliers.size(), num_matches);
  for (size_t k = 0; k < num_matches; k++) {
    TrackletId i = adapter.trackletId(k);
    if (!inliers[k]) {
      Index fc_index = geometry.getFeatureContainerIndex(i);
      CHECK_EQ(features.ids[fc_index], i);
      features.inlier[fc_index] = 0;
    }
  }

  // refine with flow
  dyno::Pose3Measurement G_i_ij_inv;
  FlowRefinement(camera_, image_container, adapter)
      .refine(G_i_ij_inv_pnp, G_i_ij_inv);
  // update geometry
  GeometryUpdater(camera_, image_container, features).updateGeometry(geometry);

  // wait until camera pose is ready!
  {
    std::unique_lock<std::mutex> lock(async_context.vo_mutex);
    async_context.vo_cv.wait(lock, [&] { return async_context.vo_ready; });
  }

  if (!async_context.vo_valid) {
    LOG(WARNING) << "Unable to process DOO j=" << object_id
                 << " as visual odometry failed!";
    success = 0;
    return;
  }

  const dyno::FrameId frame_id_j = image_container.frameId();
  const dyno::Timestamp timestamp_j = image_container.timestamp();

  // previous frame and same frame as the reference geometry (hopefully!)
  const dyno::FrameId frame_id_i = do_frame_i->getFrameId();

  // in this place we replace k with i, where k is the current frame
  const gtsam::Pose3 X_W_i = vo_estimator.getPose(previous_frame_id);
  const gtsam::Pose3 X_W_j = *async_context.vo;
  // reltive motion of object in the camera frame i, from i to j
  // without accounting for the additional camera motion between i and j
  const gtsam::Matrix66 Adj_G_i_ij_inv = G_i_ij_inv.measurement().AdjointMap();
  const gtsam::Pose3 G_i_ij_pose = G_i_ij_inv.measurement().inverse();
  const Motion3ReferenceFrame G_i_ij(G_i_ij_pose, dyno::ReferenceFrame::GLOBAL,
                                     frame_id_i, frame_id_j);
  // run covariance through adjoint
  const gtsam::Matrix66 G_i_ij_cov =
      Adj_G_i_ij_inv * G_i_ij_inv.covariance() * Adj_G_i_ij_inv.transpose();

  const HeavyPose3Measurement G_i_ij_measurement(
      dyno::Pose3Measurement(G_i_ij_pose, G_i_ij_cov),
      dyno::ReferenceFrame::GLOBAL, frame_id_i, frame_id_j);

  DoFrame::Ptr do_frame_j =
      std::make_shared<DoFrame>(frame_id_j, timestamp_j, object_id);
  do_frame_j->fill(geometry, features);
  // must be set when we have successful tracks
  do_frame_j->setRelativeMotion(G_i_ij_measurement);

  std::unordered_set<dyno::FrameId> frames_updated_set;

  if (estimator.numStates() > 0) {
    LOG(INFO) << "j=" << object_id << " solved k=" << frame_id_j
              << " last state k=" << estimator.currentFrameId();
  }

  if (!estimator.stateExists(frame_id_i)) {
    TrackletIds measurements_i;
    gtsam::Point3Vector reference_lmks;
    TrackletIds reference_lmk_ids;

    const size_t num_matches = adapter.getNumberCorrespondences();
    measurements_i.reserve(num_matches);
    reference_lmks.reserve(num_matches);
    reference_lmk_ids.reserve(num_matches);
    for (size_t idx = 0; idx < num_matches; idx++) {
      TrackletId id = adapter.trackletId(idx);
      if (!adapter.isInlier(idx)) {
        continue;
      }
      if (do_frame_i->observedLandmark(id) && estimator.landmarkExists(id)) {
        measurements_i.push_back(id);
      }

      reference_lmks.push_back(adapter.getPoint(idx));
      reference_lmk_ids.push_back(id);
    }

    // We didnt get enough tracks to init this object
    if (reference_lmks.size() < 3) {
      VLOG(50) << "Cannot init object pose from centroid as not enough "
                  "reference points!";
      success = false;
      return;
    }

    // construct the object reference frame from the centroid of the object
    // apply some basic statistical outlier rejection to avoid skewing the
    // centroid as much as possible!
    std::vector<uint8_t> point_status;
    dyno::statisticalOutlierRemoval(reference_lmks, point_status);

    gtsam::Point3Vector reference_lmks_inliers;
    reference_lmks_inliers.reserve(point_status.size());
    for (size_t i = 0; i < point_status.size(); i++) {
      if (point_status[i]) {
        reference_lmks_inliers.push_back(reference_lmks[i]);
      } else {
        // mark as outlier
        Index fc_index =
            geometry.getFeatureContainerIndex(reference_lmk_ids[i]);
        features.inlier[fc_index] = 0;
      }
    }

    if (reference_lmks_inliers.size() < 3) {
      VLOG(50) << "Cannot init object pose from centroid as not enough inlier "
                  "points!";
      // estimator.initaliseFrame(frame);
      success = false;
      return;
    }

    gtsam::Point3 t_W_i_centroid =
        X_W_i * dyno::computeCentroid(reference_lmks_inliers);
    gtsam::Pose3 L_W_i_centroid(gtsam::Rot3::Identity(), t_W_i_centroid);

    LOG(INFO) << "obj j=" << object_id << " made Anchor KF " << frame_id_i;

    // set images for this keyframe
    // memory will be cleared from inside the estimator as new keyframes are
    // added
    // TODO: unfortunately we dont have access to image_container_i (previous)
    // do_frame_i->setImages(image_container);
    estimator.initalizeNewAnchorState(do_frame_i, L_W_i_centroid);
    estimator.addMeasurements(do_frame_i, measurements_i);
    frames_updated_set.insert(frame_id_i);
  }

  std::vector<dyno::TrackletId> measurements_j;
  measurements_j.reserve(adapter.getNumberCorrespondences());
  correspondences.reserve(adapter.getNumberCorrespondences());
  // add measurements for keypoints that were tracked and already initalised
  // this will help with the BA to get intermediate frame measurements
  for (size_t idx = 0; idx < adapter.getNumberCorrespondences(); idx++) {
    TrackletId id = adapter.trackletId(idx);
    if (adapter.isInlier(idx)) {
      correspondences.push_back(id);

      if (estimator.landmarkExists(id)) {
        measurements_j.push_back(id);
      }
    }
  }

  estimator.initalizeStatesPropogate(do_frame_j, G_i_ij, X_W_j, X_W_i);
  estimator.addMeasurements(do_frame_j, measurements_j);
  frames_updated_set.insert(frame_id_j);

  const bool is_keyframe = shouldBeDoKeyFrame(estimator, do_frame_j);
  if (is_keyframe) {
    LOG(INFO) << "obj j=" << object_id << " made new Regular KF";
    // if keyframe for now just initalise keyframe in object frame

    // set images for this keyframe
    do_frame_j->setImages(image_container);
    estimator.setRegularKeyframe(frame_id_j);

    // TODO: before adding points do radial outlier rejection
    // TODO: then mark those ones as outliers
    //  and remove measurements
    // TODO: just do with PCL
    const gtsam::Pose3& L_W_i = estimator.getPose(frame_id_i);
    // transform a point in camera frame to a point in object frame
    const gtsam::Pose3 T_LC_i = L_W_i.inverse() * X_W_i;

    std::vector<dyno::TrackletId> measurements_j;
    std::vector<dyno::TrackletId> measurements_i;

    const size_t num_matches = adapter.getNumberCorrespondences();
    measurements_j.reserve(num_matches);
    measurements_i.reserve(num_matches);

    // add all measurements (that have not yet been added) to the BA
    // problem as this is a new keyframe!
    for (size_t idx = 0; idx < num_matches; idx++) {
      TrackletId id = adapter.trackletId(idx);
      if (!adapter.isInlier(idx)) {
        continue;
      }

      if (!estimator.landmarkExists(id)) {
        const gtsam::Point3& m_C = adapter.getPoint(idx);
        const gtsam::Point3& m_L = T_LC_i * m_C;
        estimator.setLandmark(id, m_L);
      }

      if (!estimator.hasMeasurement(frame_id_i, id)) {
        measurements_i.push_back(id);
      }

      if (!estimator.hasMeasurement(frame_id_j, id)) {
        measurements_j.push_back(id);
      }
    }

    estimator.addMeasurements(do_frame_i, measurements_i);
    estimator.addMeasurements(do_frame_j, measurements_j);
  }

  std::vector<dyno::FrameId> affected_in_opt;
  estimator.optimize(frame_id_j, vo_estimator, affected_in_opt,
                     params.num_dynamic_keyframes);

  estimator.removeOutliersByDetection(vo_estimator);

  frames_updated_set.insert(affected_in_opt.begin(), affected_in_opt.end());
  frames_updated = std::vector<dyno::FrameId>(frames_updated_set.begin(),
                                              frames_updated_set.end());
  success = true;
}

VioMotionPropagation Frontend::predictFromMotion(
    const dyno::FrameId frame_id, const dyno::Timestamp timestamp,
    const VioGraphEstimator& estimator, const ImuMeasurements& imu_measurements,
    const dyno::Timestamp constant_motion_max_dt) {
  const dyno::FrameId last_frame_id = estimator.currentFrameId();
  const VioGraphState& vio_state_previous =
      estimator.getVioState(last_frame_id);

  // TODO: but we add states even when we have no tracks so previous state
  //  will likely always be the previous state!
  const dyno::Timestamp dt = timestamp - vio_state_previous.timestamp;

  VioMotionPropagation propagation;
  propagation.success = false;
  if (auto imu_params = estimator.getImuConfig()) {
    // Preintegrate and predict with the current bias estimate (the previous
    // state's bias)
    const ImuError::Bias& bias = vio_state_previous.bias;
    ImuError::Ptr imu_error = std::make_shared<ImuError>(
        imu_measurements, imu_params, last_frame_id, frame_id, bias);
    const gtsam::NavState predicted_nav_state =
        imu_error->predict(vio_state_previous.navState(), bias);
    propagation.predicted_pv.pose = predicted_nav_state.pose();
    propagation.predicted_pv.velocity.linear = predicted_nav_state.velocity();
    // TODO: leaving angular blank!
    propagation.imu_error = imu_error;

    // Predicted relative pose T_km1_k. Its covariance is approximated by the
    // preintegrated (rotation, position) covariance, which ignores the
    // uncertainty of the previous velocity
    const gtsam::Pose3 T_km1_k =
        vio_state_previous.pose_W.inverse() * predicted_nav_state.pose();
    const gtsam::Matrix66 cov =
        imu_error->getPim().preintMeasCov().block<6, 6>(0, 0);
    propagation.relative_pose = std::make_shared<RelativePoseError>(
        dyno::Pose3Measurement(T_km1_k, cov), last_frame_id, frame_id);
    propagation.success = true;
    propagation.source = VioMotionPropagation::Source::IMU;
  } else if (dt < constant_motion_max_dt) {
    // TODO: can only predict with constant velocity so bar back!
    const gtsam::Pose3& previous_pose_W = vio_state_previous.pose_W;
    gtsam::Pose3 X_W_k = predictPoseConstantVelocity(
        previous_pose_W, vio_state_previous.velocity_W, dt);
    propagation.predicted_pv.pose = X_W_k;
    propagation.predicted_pv.velocity = vio_state_previous.velocity_W;

    gtsam::Matrix66 sqrt_information;
    sqrt_information.setIdentity();

    const dyno::Timestamp sqrt_dt = sqrt(dt);
    // fill rotation
    sqrt_information.block<3, 3>(0, 0) *= 0.10 / sqrt_dt;
    // fill translation
    sqrt_information.block<3, 3>(3, 3) *= 1.0 / sqrt_dt;
    const gtsam::Matrix66 cov =
        (sqrt_information.transpose() * sqrt_information).inverse();

    dyno::Pose3Measurement T_ij(previous_pose_W.inverse() * X_W_k, cov);
    propagation.relative_pose =
        std::make_shared<RelativePoseError>(T_ij, last_frame_id, frame_id);
    propagation.success = true;
    propagation.source = VioMotionPropagation::Source::PRIOR_MOTION;
  }

  return propagation;
}

class KeypointCloud {
 public:
  explicit KeypointCloud(gtsam::Point2Vector points)
      : points_(std::move(points)) {}

  std::size_t kdtree_get_point_count() const { return points_.size(); }

  double kdtree_get_pt(const std::size_t index,
                       const std::size_t dimension) const {
    return dimension == 0 ? points_[index].x() : points_[index].y();
  }

  double kdtree_distance(const double* query_point, const std::size_t index,
                         std::size_t size) const {
    double distance = 0.0;

    for (std::size_t i = 0; i < size; ++i) {
      const double diff = query_point[i] - points_[index](i);
      distance += diff * diff;
    }

    return distance;
  }

  template <class BoundingBox>
  bool kdtree_get_bbox(BoundingBox&) const {
    return false;
  }

  const gtsam::Point2& operator[](std::size_t index) const {
    return points_[index];
  }

 private:
  gtsam::Point2Vector points_;
};

using KeypointKDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, KeypointCloud>, KeypointCloud, 2,
    std::size_t>;

class KeypointSpatialIndex {
 public:
  explicit KeypointSpatialIndex(const gtsam::Point2Vector& points)
      : cloud_(points),
        tree_(2, cloud_, nanoflann::KDTreeSingleIndexAdaptorParams(10)) {
    tree_.buildIndex();
  }

  // Returns keypoint indices within radius (pixels).
  std::vector<std::size_t> radiusSearch(const gtsam::Point2& query,
                                        double radius) const {
    const double query_point[2] = {query.x(), query.y()};

    // nanoflann uses squared L2 distance.
    const double radius_squared = radius * radius;

    std::vector<std::pair<std::size_t, double>> results;

    nanoflann::SearchParams search_params;
    tree_.radiusSearch(query_point, radius_squared, results, search_params);

    std::vector<std::size_t> indices;
    indices.reserve(results.size());

    for (const auto& result : results) {
      indices.push_back(result.first);
    }

    return indices;
  }

 private:
  KeypointCloud cloud_;
  KeypointKDTree tree_;
};

inline int hammingDistance(const uint8_t* a, const uint8_t* b,
                           int descriptor_size) {
  int distance = 0;

  for (int i = 0; i < descriptor_size; ++i) {
    distance += __builtin_popcount(static_cast<unsigned>(a[i] ^ b[i]));
  }

  return distance;
}

/// A landmark of the reference keyframes that can be matched: its world point
/// and the descriptors of its keypoint in each reference keyframe seeing it
struct ReferenceLandmark {
  dyno::TrackletId landmark_id;
  gtsam::Point3 m_W;
  std::vector<const uint8_t*> descriptors;
  //! seen in a local keyframe (not only in older ones)
  bool in_local_keyframe{false};
};

/// Best and second best (distinct) landmark for one keypoint of the frame
struct BestTwoMatches {
  int best_distance = std::numeric_limits<int>::max();
  int second_best_distance = std::numeric_limits<int>::max();
  dyno::TrackletId best_landmark_id{};
  bool has_best = false;

  void update(int distance, dyno::TrackletId landmark_id) {
    if (distance < best_distance) {
      second_best_distance = best_distance;
      best_distance = distance;
      best_landmark_id = landmark_id;
      has_best = true;
    } else if (distance < second_best_distance) {
      second_best_distance = distance;
    }
  }
};

void Frontend::matchToVioMap(
    VioGraphEstimator& estimator, const ImageContainer& container,
    ViFrame::Ptr frame, bool merge,
    std::unordered_map<dyno::TrackletId, dyno::TrackletId>& merged_lmks) {
  utils::ChronoTimingStats timer_t("frontend.vo.match_to_map");
  merged_lmks.clear();

  // Search radius around the projected landmark (px), Lowe ratio, maximum
  // descriptor distance (fraction of the bits) and minimum depth (m)
  constexpr double kSearchRadius = 15.0;
  constexpr float kRatioThreshold = 0.8f;
  constexpr float kMaxHammingFraction = 0.25f;
  constexpr double kMinDepth = 0.2;
  // Geometric gates on a candidate (OKVIS2's outlier threshold is 4 px):
  // reprojection of the landmark against the keypoint, and the landmark's
  // predicted disparity against the keypoint's measured one (stereo noise is
  // roughly constant in disparity, not in depth). The reprojection gate makes
  // the effective search radius 4 px: a larger pose error loses matches
  // (to be handled by a 3D-2D RANSAC over the frame's associations).
  constexpr double kMaxReprojectionError = 4.0;
  constexpr double kMaxDisparityError = 2.0;

  const dyno::FrameId frame_id = frame->getFrameId();
  if (!frame->hasDescriptors()) {
    return;
  }
  const int descriptor_size = frame->descriptorSize();
  const int max_hamming_distance =
      static_cast<int>(descriptor_size * 8 * kMaxHammingFraction);

  // Reference keyframes: the active keyframes plus recent ones in view
  // (selected after the previous frame's BA, see VioGraph::pruneKeyframes).
  // The frame itself is not a keyframe yet.
  const std::set<dyno::FrameId>& keyframes = estimator.matchingKeyframes();
  if (keyframes.empty()) {
    return;
  }
  CHECK(keyframes.find(frame_id) == keyframes.end());
  const dyno::FrameId reference_id = *keyframes.rbegin();  // newest (logs)

  // 1. Landmarks of the reference keyframes that the frame does not already
  // track (optical flow kept those, nothing to re-associate), with one
  // descriptor per reference keyframe seeing them
  std::vector<ReferenceLandmark> reference_landmarks;
  std::unordered_map<dyno::TrackletId, size_t> reference_index;
  for (const dyno::FrameId keyframe_id : keyframes) {
    const ViFrame::Ptr reference_kf = estimator.getFramePtr(keyframe_id);
    if (!reference_kf || !reference_kf->hasDescriptors()) {
      continue;
    }
    CHECK_EQ(reference_kf->descriptorSize(), descriptor_size);
    for (size_t i = 0; i < reference_kf->numKeypoints(); ++i) {
      const dyno::TrackletId landmark_id = reference_kf->ids[i];
      MapPoint map_point;
      if (frame->observedLandmark(landmark_id) ||
          !estimator.getMapPoint(landmark_id, map_point)) {
        continue;
      }
      const auto [valid, descriptor] = reference_kf->getDescriptorByIndex(i);
      if (!valid || descriptor == nullptr) {
        continue;
      }
      auto [it, inserted] =
          reference_index.emplace(landmark_id, reference_landmarks.size());
      if (inserted) {
        reference_landmarks.push_back({landmark_id, map_point.p_W, {}});
      }
      reference_landmarks[it->second].descriptors.push_back(descriptor);
      reference_landmarks[it->second].in_local_keyframe |=
          estimator.keyFrames().count(keyframe_id) > 0;
    }
  }

  // 2. Frames whose ids would be renamed by a merge (those used by the next
  // BA): a merge is rejected if any of them observed both ids, since the two
  // are then distinct landmarks
  std::set<dyno::FrameId> window_frames = estimator.keyFrames();
  window_frames.insert(frame_id);
  window_frames.insert(frame_id - 1u);
  const auto coObserved = [&](dyno::TrackletId id_a, dyno::TrackletId id_b) {
    for (const dyno::FrameId fid : window_frames) {
      const ViFrame::Ptr window_frame = estimator.getFramePtr(fid);
      if (window_frame && window_frame->observedLandmark(id_a) &&
          window_frame->observedLandmark(id_b)) {
        return true;
      }
    }
    return false;
  };

  // 3. KD-tree over the frame's keypoints
  gtsam::Point2Vector keypoint_locations;
  keypoint_locations.reserve(frame->numKeypoints());
  for (size_t i = 0; i < frame->numKeypoints(); ++i) {
    gtsam::Point2 pt;
    frame->getKeypointByIndex(i, pt);
    keypoint_locations.push_back(pt);
  }
  const KeypointSpatialIndex spatial_index(keypoint_locations);

  // 4. Project each reference landmark into the frame (pose from VO, before
  // the BA) and compare descriptors with the untracked keypoints nearby
  const gtsam::Pose3 X_C_W = estimator.getPose(frame_id).inverse();
  // rejects projections outside the image or onto an object
  const BoundsChecker bounds_checker(container.objectMotionMask());
  std::vector<BestTwoMatches> best_matches(frame->numKeypoints());
  std::unordered_map<dyno::TrackletId, Keypoint> projected_landmarks;
  size_t num_in_view = 0;
  size_t num_rejected_descriptor = 0, num_rejected_reprojection = 0,
         num_rejected_disparity = 0;
  for (const ReferenceLandmark& landmark : reference_landmarks) {
    const gtsam::Point3 m_C = X_C_W * landmark.m_W;
    if (m_C.z() <= kMinDepth) {
      continue;
    }
    Keypoint projected;
    camera_->project(m_C, &projected);
    if (!bounds_checker(projected, dyno::background_label)) {
      continue;
    }
    num_in_view++;
    projected_landmarks.emplace(landmark.landmark_id, projected);

    for (const size_t keypoint_idx :
         spatial_index.radiusSearch(projected, kSearchRadius)) {
      // only keypoints that are not landmarks yet (new tracks since the
      // reference keyframe)
      const dyno::TrackletId tid = frame->ids[keypoint_idx];
      if (estimator.landmarkExists(tid) ||
          coObserved(tid, landmark.landmark_id)) {
        continue;
      }
      const auto [valid, query_descriptor] =
          frame->getDescriptorByIndex(keypoint_idx);
      if (!valid || query_descriptor == nullptr) {
        continue;
      }
      // best distance over the landmark's reference descriptors
      int distance = std::numeric_limits<int>::max();
      for (const uint8_t* descriptor : landmark.descriptors) {
        distance = std::min(
            distance,
            hammingDistance(query_descriptor, descriptor, descriptor_size));
      }
      if (distance > max_hamming_distance) {
        num_rejected_descriptor++;
        continue;
      }
      if ((projected - keypoint_locations[keypoint_idx]).norm() >
          kMaxReprojectionError) {
        num_rejected_reprojection++;
        continue;
      }
      // fx * b from the keypoint's own stereo measurement (disparity * depth)
      const gtsam::StereoPoint2& stereo = frame->measurements[keypoint_idx];
      const double disparity = stereo.uL() - stereo.uR();
      const double fx_b = disparity * frame->lmks_C[keypoint_idx].z();
      if (std::abs(fx_b / m_C.z() - disparity) > kMaxDisparityError) {
        num_rejected_disparity++;
        continue;
      }
      best_matches[keypoint_idx].update(distance, landmark.landmark_id);
    }
  }

  // 5. Ratio test (when a second distinct candidate exists), then one-to-one
  // associations, best descriptor distance first
  std::vector<VioMapMatch> candidates;
  for (size_t i = 0; i < best_matches.size(); ++i) {
    const BestTwoMatches& best = best_matches[i];
    if (!best.has_best) {
      continue;
    }
    if (best.second_best_distance != std::numeric_limits<int>::max() &&
        best.best_distance >= kRatioThreshold * best.second_best_distance) {
      continue;
    }
    candidates.push_back(
        {static_cast<Index>(i), best.best_landmark_id, best.best_distance});
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const VioMapMatch& a, const VioMapMatch& b) {
              return a.hamming_distance < b.hamming_distance;
            });
  std::vector<VioMapMatch> associated;
  std::unordered_set<dyno::TrackletId> matched_landmarks;
  for (const VioMapMatch& match : candidates) {
    if (matched_landmarks.insert(match.landmark_id).second) {
      associated.push_back(match);
    }
  }

  // 6. Verification: the matches must agree on one camera pose (3D-2D
  // RANSAC), independently of the VO pose used for the gates above
  std::unordered_map<dyno::TrackletId, gtsam::Point3> landmarks_W;
  std::unordered_map<dyno::TrackletId, bool> landmark_in_local_keyframe;
  for (const ReferenceLandmark& landmark : reference_landmarks) {
    if (matched_landmarks.count(landmark.landmark_id)) {
      landmarks_W.emplace(landmark.landmark_id, landmark.m_W);
      landmark_in_local_keyframe.emplace(landmark.landmark_id,
                                         landmark.in_local_keyframe);
    }
  }
  const std::vector<VioMapMatch> matches =
      verifyMapMatches(estimator, *frame, associated, landmarks_W);
  size_t num_from_older = 0;
  for (const VioMapMatch& match : matches) {
    num_from_older += landmark_in_local_keyframe.at(match.landmark_id) ? 0 : 1;
  }

  // 7. Statistics: descriptor distance and distance (px) between the
  // projected landmark and the matched keypoint
  std::vector<double> hamming, pixel;
  for (const VioMapMatch& match : matches) {
    hamming.push_back(match.hamming_distance);
    pixel.push_back((projected_landmarks.at(match.landmark_id) -
                     keypoint_locations[match.keypoint_index])
                        .norm());
  }
  LOG(INFO) << "VIO map matching k=" << frame_id
            << " ref kfs=" << dyno::container_to_string(keyframes)
            << ": reference landmarks=" << reference_landmarks.size()
            << " in view=" << num_in_view
            << " rejected (descriptor=" << num_rejected_descriptor
            << " reprojection=" << num_rejected_reprojection
            << " disparity=" << num_rejected_disparity
            << ") candidates=" << candidates.size()
            << " associated=" << associated.size()
            << " matches=" << matches.size()
            << " (from older kfs only=" << num_from_older << ") hamming med="
            << (hamming.empty() ? 0.0 : dyno::calculateMedian(hamming))
            << " max="
            << (hamming.empty()
                    ? 0.0
                    : *std::max_element(hamming.begin(), hamming.end()))
            << " px med="
            << (pixel.empty() ? 0.0 : dyno::calculateMedian(pixel))
            << " bits=" << descriptor_size * 8 << " merge=" << merge;

  // Map matching test (--debug_drop_tracks_every): which of the dropped
  // tracks were landmarks of the reference keyframe, in view, and re-found.
  // Matches to other landmarks are tracks optical flow lost by itself (not
  // necessarily wrong).
  if (isDropTestFrame(frame_id)) {
    // re-detected: a keypoint that is not a landmark within the
    // reprojection gate of the dropped landmark's projection (an upper bound
    // on what the matching can re-find)
    size_t dropped_in_reference = 0, dropped_in_view = 0, redetected = 0,
           refound = 0;
    for (const ReferenceLandmark& landmark : reference_landmarks) {
      dropped_in_reference += dropped_tracks_.count(landmark.landmark_id);
    }
    for (const auto& [landmark_id, projected] : projected_landmarks) {
      if (!dropped_tracks_.count(landmark_id)) {
        continue;
      }
      dropped_in_view++;
      for (const size_t keypoint_idx :
           spatial_index.radiusSearch(projected, kMaxReprojectionError)) {
        if (!estimator.landmarkExists(frame->ids[keypoint_idx])) {
          redetected++;
          break;
        }
      }
    }
    for (const VioMapMatch& match : matches) {
      refound += dropped_tracks_.count(match.landmark_id);
    }
    LOG(INFO) << "Drop test k=" << frame_id
              << ": dropped=" << dropped_tracks_.size()
              << " landmarks of ref kf=" << dropped_in_reference
              << " in view=" << dropped_in_view << " re-detected=" << redetected
              << " re-found=" << refound
              << " other matches=" << matches.size() - refound;
  }

  if (FLAGS_vio_map_matching_debug_images) {
    writeMapMatchingDebugImage(container, reference_id, keypoint_locations,
                               projected_landmarks, matches);
  }

  if (!merge) {
    return;
  }

  // 8. Merge: the keypoint's new track takes the landmark's id in every frame
  // of the next BA (older frames keep the old id). The new track has no BA
  // observations yet (it is not a landmark), so nothing else to combine.
  for (const VioMapMatch& match : matches) {
    const dyno::TrackletId from_id = frame->ids[match.keypoint_index];
    const dyno::TrackletId to_id = match.landmark_id;
    for (const dyno::FrameId fid : window_frames) {
      const ViFrame::Ptr window_frame = estimator.getFramePtr(fid);
      if (!window_frame) {
        continue;
      }
      auto& local_indices = window_frame->local_indices;
      const auto from_it = local_indices.find(from_id);
      if (from_it == local_indices.end()) {
        continue;
      }
      // checked in step 4 (coObserved)
      CHECK(local_indices.find(to_id) == local_indices.end());
      const Index index = from_it->second;
      local_indices.erase(from_it);
      local_indices.emplace(to_id, index);
      CHECK_EQ(window_frame->ids[index], from_id);
      window_frame->ids[index] = to_id;
    }
    estimator.mergeLandmark(from_id, to_id);
    merged_lmks.emplace(from_id, to_id);
  }
}

std::vector<VioMapMatch> Frontend::verifyMapMatches(
    const VioGraphEstimator& estimator, const ViFrame& frame,
    const std::vector<VioMapMatch>& matches,
    const std::unordered_map<dyno::TrackletId, gtsam::Point3>& landmarks_W)
    const {
  // Below kMinMatches the RANSAC cannot tell a consistent set from chance, so
  // no match is kept. The inlier threshold is the reprojection gate's (4 px);
  // the set is trusted only if most of it is consistent (kMinInlierRatio).
  // Arbitrary constants (OKVIS2-like, not tuned).
  constexpr size_t kMinMatches = 6;
  constexpr double kMinInlierRatio = 0.7;
  constexpr int kMaxIterations = 50;
  constexpr double kInlierReprojectionError = 4.0;
  dyno::utils::ChronoTimingStats timer_t("frontend.vo.map_matching_ransac");
  if (matches.size() < kMinMatches) {
    VLOG(10) << "Map matching RANSAC: " << matches.size()
             << " matches, too few to verify (none kept)";
    return {};
  }

  // correspondences: landmark (world) <-> keypoint bearing (camera)
  const ComputeBearing compute_bearing(camera_->getParams());
  opengv::bearingVectors_t bearings;
  opengv::points_t points;
  bearings.reserve(matches.size());
  points.reserve(matches.size());
  for (const VioMapMatch& match : matches) {
    gtsam::Point2 keypoint;
    frame.getKeypointByIndex(match.keypoint_index, keypoint);
    bearings.push_back(compute_bearing(keypoint));
    points.push_back(landmarks_W.at(match.landmark_id));
  }

  // P3P (Kneip) RANSAC: the model is the camera pose in the world
  using AbsolutePoseProblem =
      opengv::sac_problems::absolute_pose::AbsolutePoseSacProblem;
  opengv::absolute_pose::CentralAbsoluteAdapter adapter(bearings, points);
  opengv::sac::Ransac<AbsolutePoseProblem> ransac;
  ransac.sac_model_ = std::make_shared<AbsolutePoseProblem>(
      adapter, AbsolutePoseProblem::KNEIP);
  ransac.threshold_ =
      computeOpenGvRansacThreshold(kInlierReprojectionError, camera_);
  ransac.max_iterations_ = kMaxIterations;
  ransac.computeModel(0);

  const double inlier_ratio =
      static_cast<double>(ransac.inliers_.size()) / matches.size();
  const gtsam::Pose3 X_W_ransac =
      utils::openGvTfToGtsamPose3(ransac.model_coefficients_);
  const gtsam::Pose3 vo_to_ransac =
      estimator.getPose(frame.getFrameId()).between(X_W_ransac);
  VLOG(5) << "Map matching RANSAC k=" << frame.getFrameId() << ": "
          << ransac.inliers_.size() << "/" << matches.size()
          << " inliers, pose vs VO "
          << vo_to_ransac.translation().norm() * 100.0 << " cm "
          << vo_to_ransac.rotation().axisAngle().second * 180.0 / M_PI
          << " deg";
  if (inlier_ratio < kMinInlierRatio) {
    return {};
  }

  std::vector<VioMapMatch> inliers;
  inliers.reserve(ransac.inliers_.size());
  for (const int index : ransac.inliers_) {
    inliers.push_back(matches.at(static_cast<size_t>(index)));
  }
  return inliers;
}

void Frontend::applyMapMatchMerges(
    VioGraphEstimator& estimator, ViFrame::Ptr frame,
    const std::unordered_map<dyno::TrackletId, dyno::TrackletId>& merged_lmks,
    FeatureBlockContainer& features, FeatureBlockGeometry& geometry,
    std::unordered_set<TrackletId>& correspondences,
    std::unordered_set<KeypointIdentifier>& new_measurements) const {
  if (merged_lmks.empty()) {
    return;
  }
  const dyno::FrameId frame_id = frame->getFrameId();
  std::vector<dyno::TrackletId> observed_landmarks;
  observed_landmarks.reserve(merged_lmks.size());
  for (const auto& [from_id, to_id] : merged_lmks) {
    // tracker state: the track continues under the landmark's id from the
    // next frame on
    const Index fc_index = geometry.getFeatureContainerIndex(from_id);
    CHECK_EQ(features.ids[fc_index], from_id);
    features.ids[fc_index] = to_id;

    // this frame's geometry (used by outlier removal below)
    const Index local_index = geometry.local_indices.at(from_id);
    CHECK_EQ(geometry.ids[local_index], from_id);
    geometry.ids[local_index] = to_id;
    geometry.local_indices.erase(from_id);
    geometry.local_indices.emplace(to_id, local_index);

    if (correspondences.erase(from_id) > 0) {
      correspondences.insert(to_id);
    }
    // the frame now observes an existing landmark: add it to the BA
    observed_landmarks.push_back(to_id);
    new_measurements.emplace(frame_id, to_id, dyno::background_label);
  }
  estimator.addMeasurements(frame, observed_landmarks);
  VLOG(10) << "Merged " << merged_lmks.size()
           << " tracks into landmarks at k=" << frame_id;
}

void Frontend::writeMapMatchingDebugImage(
    const ImageContainer& container, dyno::FrameId reference_id,
    const gtsam::Point2Vector& keypoints,
    const std::unordered_map<dyno::TrackletId, Keypoint>& projected_landmarks,
    const std::vector<VioMapMatch>& matches) const {
  cv::Mat image = container.rgb().clone();
  if (image.channels() == 1) {
    cv::cvtColor(image, image, cv::COLOR_GRAY2BGR);
  }
  // grey: landmarks of the reference keyframe projected into the frame
  for (const auto& [landmark_id, projected] : projected_landmarks) {
    cv::circle(image, utils::gtsamPointToCv<float>(projected), 3,
               cv::Scalar(150, 150, 150), 1, cv::LINE_AA);
  }
  // green: matches, line from the projected landmark to the keypoint
  for (const VioMapMatch& match : matches) {
    const cv::Point2f projected =
        utils::gtsamPointToCv<float>(projected_landmarks.at(match.landmark_id));
    const cv::Point2f observed =
        utils::gtsamPointToCv<float>(keypoints[match.keypoint_index]);
    cv::line(image, projected, observed, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
    cv::circle(image, observed, 4, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
  }
  cv::putText(image,
              "k=" + std::to_string(container.frameId()) +
                  " ref=" + std::to_string(reference_id) +
                  " matches=" + std::to_string(matches.size()),
              cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7,
              cv::Scalar(0, 0, 255), 2);

  const std::filesystem::path folder =
      std::filesystem::path(FLAGS_output_path) / "vio_map_matching";
  std::filesystem::create_directories(folder);
  cv::imwrite(
      (folder / (std::to_string(container.frameId()) + ".png")).string(),
      image);
}

struct StereoMeasurementFiller {
  const gtsam::Pose3 left_Pose_right;
  const gtsam::Cal3_S2 mono_cal;

  using GtsamCamera = dyno::Camera::CameraImpl;

  StereoMeasurementFiller(const dyno::Camera::Ptr& camera)
      : left_Pose_right(dyno::RGBDCamera::StereoExtrinsics(camera)),
        mono_cal(dyno::Camera::Calibration(camera)) {}

  bool fill(dyno::TrackletId id, gtsam::CameraSet<GtsamCamera>& camera_set,
            gtsam::Point2Vector& measurements, const ViFrame::Ptr& frame_k,
            const gtsam::Pose3& X_W_k) const {
    if (!frame_k->observedLandmark(id)) {
      return false;
    }

    const gtsam::Pose3& left_pose = X_W_k;
    const GtsamCamera left_camera_i(left_pose, mono_cal);

    const gtsam::Pose3 rightPose = left_pose.compose(left_Pose_right);
    const GtsamCamera right_camera_i(rightPose, mono_cal);

    const gtsam::StereoPoint2& z = frame_k->stereoPointById(id);
    camera_set.push_back(left_camera_i);
    measurements.push_back(z.point2());

    if (!std::isnan(z.uR())) {  // if right point is valid
      camera_set.push_back(right_camera_i);
      measurements.push_back(z.right());
    }

    return true;
  }
};

size_t Frontend::temporalVioTriangultion(
    VioGraphEstimator& estimator, ViFrame::Ptr frame,
    std::unordered_set<KeypointIdentifier>& new_measurements) {
  const size_t num_threads = std::max(1u, std::thread::hardware_concurrency());
  const size_t num_tracklets = frame->numKeypoints();
  const size_t chunk_size = (num_tracklets + num_threads - 1) / num_threads;
  const dyno::FrameId frame_id = frame->getFrameId();

  using GtsamCamera = dyno::Camera::CameraImpl;
  gtsam::SharedNoiseModel model = gtsam::noiseModel::Isotropic::Sigma(2, 2.0);

  gtsam::TriangulationParameters triangulation_params;
  triangulation_params.noiseModel = model;
  // set maximum average reprojection threshold
  triangulation_params.dynamicOutlierRejectionThreshold = 2.0;

  // get active keyframes
  const std::set<dyno::FrameId> all_frames = estimator.keyFrames();
  std::vector<FrameId> query_frames_for_triangulation(all_frames.begin(),
                                                      all_frames.end());

  const StereoMeasurementFiller stereo_measurement_filler(camera_);

  dyno::utils::ChronoTimingStats triangulate_t("frontend.vo.triangulate");
  AlignedVector<MatchInfo> match_infos(num_tracklets);
  std::vector<dyno::FrameIds> matching_frames(num_tracklets);

  tbb::parallel_for(
      tbb::blocked_range<size_t>(0, num_tracklets, chunk_size),
      [&](const tbb::blocked_range<size_t>& range) {
        const std::vector<TrackletId>& ids = frame->ids;
        for (size_t i = range.begin(); i != range.end(); ++i) {
          const dyno::TrackletId tracklet_id = ids[i];

          if (estimator.landmarkExists(tracklet_id)) {
            continue;
          }

          gtsam::CameraSet<GtsamCamera> camera_set;
          gtsam::Point2Vector measurements;
          // frames used for triangulation
          FrameIds used_frames;

          // Search all candidate frames for this tracklet.
          for (const auto other_frame_id : query_frames_for_triangulation) {
            CHECK(estimator.poseExists(other_frame_id));

            const ViFrame::Ptr& other_vi_frame =
                estimator.getFramePtr(other_frame_id);
            CHECK_NOTNULL(other_vi_frame);

            const gtsam::Pose3& X_W_other = estimator.getPose(other_frame_id);

            // add measurements for all keyframes
            if (stereo_measurement_filler.fill(tracklet_id, camera_set,
                                               measurements, other_vi_frame,
                                               X_W_other)) {
              used_frames.push_back(other_frame_id);
            }
          }

          // add measurements for current frame
          if (stereo_measurement_filler.fill(tracklet_id, camera_set,
                                             measurements, frame,
                                             estimator.getPose(frame_id))) {
            used_frames.push_back(frame->getFrameId());
          }

          auto m_W_result = dyno::triangulateSafe<GtsamCamera>(
              camera_set, measurements, triangulation_params, true);

          // LOG(INFO) << "i=" << tracked_id << " " << count;
          // LOG(INFO) << m_W_result;

          // TODO: add extra checks
          if (m_W_result) {
            gtsam::Point3 m_W = *m_W_result;
            match_infos[i] = MatchInfo{m_W, tracklet_id, true, 0.0};
            matching_frames[i] = used_frames;
          }
        }
      });

  std::vector<dyno::KeypointIdentifier> observations;
  observations.reserve(match_infos.size());

  for (size_t i = 0; i < match_infos.size(); i++) {
    const MatchInfo& match_info = match_infos[i];
    if (!match_info.is_valid) {
      continue;
    }

    CHECK(!estimator.landmarkExists(match_info.id));
    estimator.setLandmark(match_info.id, match_info.m_W);

    // keyframes used for triangulation
    const dyno::FrameIds& matched_frames = matching_frames[i];
    for (dyno::FrameId k0 : matched_frames) {
      // check we havent already added this measurement
      if (!estimator.hasMeasurement(k0, match_info.id)) {
        observations.push_back(dyno::KeypointIdentifier{k0, match_info.id, 0});
      }
    }
  }
  estimator.addMeasurements(observations);
  new_measurements.insert(observations.begin(), observations.end());
  triangulate_t.stop();

  return observations.size();
}

namespace {
/// Least-squares translation t for a known rotation R from correspondences
/// (point P in the reference frame, bearing f in the current camera): each
/// gives (R f) x (P - t) = 0, i.e. [R f]_x t = [R f]_x P (two independent
/// equations). False if the system is degenerate.
bool translationFromKnownRotation(const FrameAbsoluteAdaptor& adaptor,
                                  const gtsam::Matrix3& R,
                                  const std::vector<size_t>& indices,
                                  gtsam::Vector3& t) {
  gtsam::Matrix3 A = gtsam::Matrix3::Zero();
  gtsam::Vector3 b = gtsam::Vector3::Zero();
  for (size_t i : indices) {
    const gtsam::Vector3 ray = R * adaptor.getBearingVector(i);
    const gtsam::Matrix3 S = gtsam::skewSymmetric(ray);
    // normal equations of S t = S P
    A += S.transpose() * S;
    b += S.transpose() * S * adaptor.getPoint(i);
  }
  const Eigen::FullPivLU<gtsam::Matrix3> lu(A);
  if (lu.rank() < 3) {
    return false;
  }
  t = lu.solve(b);
  return t.allFinite();
}

/// Inlier test used by OpenGV's absolute pose RANSAC: 1 - cos(angle) between
/// the measured bearing and the direction to the transformed point
double bearingError(const FrameAbsoluteAdaptor& adaptor, size_t i,
                    const gtsam::Matrix3& R, const gtsam::Vector3& t) {
  const gtsam::Vector3 p_cur = R.transpose() * (adaptor.getPoint(i) - t);
  return 1.0 - adaptor.getBearingVector(i).dot(p_cur.normalized());
}
}  // namespace

std::vector<int> Frontend::knownRotationInliers(
    const FrameAbsoluteAdaptor& adaptor, const gtsam::Rot3& known_rotation,
    double ransac_threshold, int max_iterations) const {
  const size_t num_matches = adaptor.getNumberCorrespondences();
  const gtsam::Matrix3 R = known_rotation.matrix();

  // RANSAC: translation from 2 random correspondences, keep the hypothesis
  // with the most inliers (fixed seed: repeatable)
  std::mt19937 rng(42);
  std::uniform_int_distribution<size_t> pick(0, num_matches - 1);
  std::vector<int> best_inliers;
  for (int it = 0; it < max_iterations; it++) {
    const size_t i0 = pick(rng);
    const size_t i1 = pick(rng);
    if (i0 == i1) continue;
    gtsam::Vector3 t;
    if (!translationFromKnownRotation(adaptor, R, {i0, i1}, t)) continue;

    std::vector<int> hypothesis_inliers;
    for (size_t i = 0; i < num_matches; i++) {
      if (bearingError(adaptor, i, R, t) < ransac_threshold) {
        hypothesis_inliers.push_back(int(i));
      }
    }
    if (hypothesis_inliers.size() > best_inliers.size()) {
      best_inliers = std::move(hypothesis_inliers);
    }
  }
  return best_inliers;
}

bool Frontend::solve3d2dRansac(
    gtsam::Pose3& pose, std::vector<bool>& inliers,
    FrameAbsoluteAdaptor& adaptor, double ransac_threshold, int max_iterations,
    const std::optional<gtsam::Rot3>& known_rotation) const {
  dyno::utils::ChronoTimingStats pnp_t("frontend.pnp");
  const size_t num_matches = adaptor.getNumberCorrespondences();
  if (num_matches < 5) {
    VLOG(10) << "3D2D RANSAC failed: not enough matches";
    return false;
  }

  using AbsolutePoseProblem =
      opengv::sac_problems::absolute_pose::AbsolutePoseSacProblem;
  // Candidate correspondences for the P3P RANSAC: all of them, or with a
  // known (predicted) rotation only those consistent with it. This rejects
  // points that do not move with the camera; P3P still estimates the pose.
  std::vector<int> candidates;
  if (known_rotation) {
    candidates =
        knownRotationInliers(adaptor, *known_rotation,
                             known_rotation_threshold_3d_2d_, max_iterations);
  } else {
    candidates.resize(num_matches);
    std::iota(candidates.begin(), candidates.end(), 0);
  }
  if (candidates.size() < 5) {
    VLOG(10) << "3D2D RANSAC failed: not enough candidate matches ("
             << candidates.size() << ")";
    return false;
  }

  // minimal P3P (Kneip) RANSAC over the candidates
  auto problem = std::make_shared<AbsolutePoseProblem>(
      adaptor, AbsolutePoseProblem::KNEIP, candidates);

  opengv::sac::Ransac<AbsolutePoseProblem> ransac;
  ransac.sac_model_ = problem;
  ransac.threshold_ = ransac_threshold;
  ransac.max_iterations_ = max_iterations;

  // run the ransac
  ransac.computeModel(0);

  // acceptance relative to all matches (not only the candidates), as without
  // a known rotation
  int ransac_inliers = int(ransac.inliers_.size());
  float ransac_ratio = float(ransac_inliers) / float(num_matches);
  const bool ransac_success = ransac_inliers > 10 && ransac_ratio > 0.6;

  if (!ransac_success) {
    VLOG(10) << "3D2D RANSAC failed: not enough inliers (" << ransac_inliers
             << ") or ransac ratio (" << ransac_ratio << ") failed!";
    return false;
  }

  pose = utils::openGvTfToGtsamPose3(ransac.model_coefficients_);
  std::vector<bool> inliers_v(num_matches, false);
  for (size_t k = 0; k < (size_t)ransac_inliers; k++) {
    inliers_v.at(size_t(ransac.inliers_.at(k))) = true;
  }
  inliers = std::move(inliers_v);
  return true;
}

bool Frontend::shouldBeViKeyFrame(const VioGraphEstimator& estimator,
                                  ViFrame::Ptr frame) const {
  dyno::utils::ChronoTimingStats timer_t("frontend.vi_kf_selection");
  if (frame->frame_id < 4) {
    // just starting, so yes, we need this as a new keyframe
    return true;
  }

  if (!vi_tracking_condition_.is_initalized) return false;

  // TODO: not initalised!
  const auto& camera_params = camera_->getParams();
  const int rows = camera_params.ImageHeight() / 10;
  const int cols = camera_params.ImageWidth() / 10;

  const double kptradius_ = 0.09;
  const double radius = double(std::min(rows, cols)) * kptradius_;

  // TODO: careful this does not grow forever as this will just take up more and
  // more time!
  std::set<FrameId> all_frames = estimator.keyFrames();

  const size_t num_keypoints = frame->numKeypoints();

  cv::Mat matches = cv::Mat::zeros(rows, cols, CV_8UC1);
  cv::Mat detections = cv::Mat::zeros(rows, cols, CV_8UC1);

  int intersection_count = 0;
  int union_count = 0;

  // lets test without overlap of current frame
  // because we have not yet initalised points in the map based on point in the
  // current frame when we call this function: just for tesgin!
  cv::Point2f keypoint;
  for (size_t i = 0; i < num_keypoints; i++) {
    frame->getCvKeypointByIndex(i, keypoint);
    cv::circle(detections, keypoint * 0.1, int(radius), cv::Scalar(255),
               cv::FILLED);

    TrackletId id = frame->ids[i];
    if (estimator.landmarkExists(id)) {
      cv::circle(matches, keypoint * 0.1, int(radius), cv::Scalar(255),
                 cv::FILLED);
    }
  }

  // IoU of the current frame's map-matched coverage against its detections
  // (computed once, after all keypoints have been drawn)
  {
    cv::Mat intersectionMask, unionMask;
    cv::bitwise_and(matches, detections, intersectionMask);
    cv::bitwise_or(matches, detections, unionMask);
    intersection_count = cv::countNonZero(intersectionMask);
    union_count = cv::countNonZero(unionMask);
  }

  // // overlap of current frame with landmarks!
  double overlap = double(intersection_count) / double(union_count);
  // double overlap = 100;

  double overlap_others = 0.0;
  for (auto other_frame_id : all_frames) {
    cv::Mat matches = cv::Mat::zeros(rows, cols, CV_8UC1);
    cv::Mat detections = cv::Mat::zeros(rows, cols, CV_8UC1);

    ViFrame::Ptr other_frame = estimator.getFramePtr(other_frame_id);
    CHECK_NOTNULL(other_frame);

    const size_t num_other_keypoints = other_frame->numKeypoints();

    cv::Point2f keypoint;
    for (size_t i = 0; i < num_other_keypoints; i++) {
      other_frame->getCvKeypointByIndex(i, keypoint);
      cv::circle(detections, keypoint * 0.1, int(radius), cv::Scalar(255),
                 cv::FILLED);

      // check both if we have a match AND that the landmark is in the BA (ie
      // has been tracked and initalised)
      TrackletId id = other_frame->ids[i];
      if (estimator.landmarkExists(id) && frame->observedLandmark(id)) {
        cv::circle(matches, keypoint * 0.1, int(radius), cv::Scalar(255),
                   cv::FILLED);
      }
    }

    // IoU
    cv::Mat intersectionMask, unionMask;
    cv::bitwise_and(matches, detections, intersectionMask);
    cv::bitwise_or(matches, detections, unionMask);
    int intersection_count = cv::countNonZero(intersectionMask);
    int union_count = cv::countNonZero(unionMask);

    overlap_others = std::max(overlap_others,
                              double(intersection_count) / double(union_count));
  }

  overlap = std::min(overlap_others, overlap);
  // take a decision
  if (num_keypoints < 14) {
    // a respectable keyframe needs some detections...
    return false;
  }

  const double overlap_thresh = 0.55;  // spatial redundancy
  if (overlap > overlap_thresh
      /*&& double(numMatches)/double(numKeypoints) > 0.35*/) {
    return false;
  } else {
    return true;
  }
}

void Frontend::ObjectKeyframeMetrics::computeCovariance(
    const std::vector<Eigen::Vector2d>& pts, Eigen::Matrix2d& cov,
    Eigen::Vector2d& mean) {
  const int N = static_cast<int>(pts.size());

  if (N == 0) {
    cov.setIdentity();
    mean.setZero();
    return;
  }

  // // --- stack into matrix (2 x N)
  // Eigen::Matrix<double, 2, Eigen::Dynamic> X(2, N);

  // for (int i = 0; i < N; ++i) {
  //   X.col(i) = pts[i];
  // }

  // // --- mean (vectorized)
  // mean = X.rowwise().mean();

  // // --- center in one shot
  // Eigen::Matrix<double, 2, Eigen::Dynamic> Xc = X.colwise() - mean;

  // // --- covariance (fully batched)
  // cov = (Xc * Xc.transpose()) / double(N);
  // Compute mean.
  mean.setZero();
  for (const auto& pt : pts) {
    mean += pt;
  }
  mean /= static_cast<double>(N);

  // Compute covariance.
  cov.setZero();
  for (const auto& pt : pts) {
    const Eigen::Vector2d centered = pt - mean;
    cov.noalias() += centered * centered.transpose();
  }
  cov /= static_cast<double>(N);
}

double Frontend::ObjectKeyframeMetrics::computeCoverage(
    const std::vector<Eigen::Vector2d>& pts_ref,
    const std::vector<Eigen::Vector2d>& pts_target, double radius) {
  if (pts_ref.empty() || pts_target.empty()) return 0.0;

  const int N = pts_target.size();
  const double r2 = radius * radius;

  // --- pack current points into matrix (2 x N)
  Eigen::Matrix2Xd C(2, N);
  for (int i = 0; i < N; ++i) C.col(i) = pts_target[i];

  int covered = 0;

  for (const auto& k : pts_ref) {
    // broadcast subtraction (vectorized)
    Eigen::ArrayXd dx = C.row(0).array() - k.x();
    Eigen::ArrayXd dy = C.row(1).array() - k.y();

    // squared distances (SIMD)
    Eigen::ArrayXd d2 = dx.square() + dy.square();

    // check if any point is within radius
    if ((d2 < r2).any()) {
      covered++;
    }
  }

  return static_cast<double>(covered) / pts_ref.size();
}

bool Frontend::shouldBeDoKeyFrame(const DoGraphEstimator& estimator,
                                  DoFrame::Ptr frame) const {
  const std::set<dyno::FrameId>& keyframes = estimator.activeKeyframes();
  if (keyframes.size() < 3) {
    return true;
  }

  dyno::FrameId last_keyframe_id = *keyframes.rbegin();
  const DoFrame::Ptr& last_keyframe = estimator.getFramePtr(last_keyframe_id);
  CHECK_NOTNULL(last_keyframe);

  std::vector<Eigen::Vector2d> pts_kf;
  std::vector<Eigen::Vector2d> pts_cur;

  const size_t num_keypoints = frame->numKeypoints();
  const std::vector<TrackletId>& ids = frame->ids;
  for (size_t i = 0; i < num_keypoints; i++) {
    TrackletId id = ids[i];

    // TODO: and is in estimator!!
    if (last_keyframe->observedLandmark(id)) {
      dyno::Keypoint keypoint_curr;
      frame->getKeypointByIndex(i, keypoint_curr);

      const dyno::Keypoint keypoint_kp = last_keyframe->keypointById(id);

      pts_cur.push_back(keypoint_curr);
      pts_kf.push_back(keypoint_kp);
    }
  }

  Eigen::Matrix2d cov_kf, cov_cur;
  Eigen::Vector2d mean_kf, mean_cur;

  ObjectKeyframeMetrics::computeCovariance(pts_kf, cov_kf, mean_kf);
  ObjectKeyframeMetrics::computeCovariance(pts_cur, cov_cur, mean_cur);

  // --- eigenvalues
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver_kf(cov_kf);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver_cur(cov_cur);

  const Eigen::Vector2d eig_kf = solver_kf.eigenvalues();
  const Eigen::Vector2d eig_cur = solver_cur.eigenvalues();

  // --- scale ratio (0..1-ish)
  const double scale_ratio = std::sqrt((eig_cur.sum()) / (eig_kf.sum() + 1e-9));

  // --- shape score (0..1)
  // Eigen guarantees ascending order
  const double kf_min = eig_kf(0);
  const double kf_max = eig_kf(1);

  const double cur_min = eig_cur(0);
  const double cur_max = eig_cur(1);

  const double ratio_kf = kf_min / (kf_max + 1e-9);
  const double ratio_cur = cur_min / (cur_max + 1e-9);

  const double shape_score =
      std::min(ratio_cur / (ratio_kf + 1e-9), ratio_kf / (ratio_cur + 1e-9));

  const double coverage =
      ObjectKeyframeMetrics::computeCoverage(pts_kf, pts_cur);

  bool distribution_degraded = shape_score < 0.3;  // structure collapsed

  bool coverage_lost = coverage < 0.3;  // drift outside expected region

  // 1.0 (ish) means no scale change
  // > 1 is increase in size, < 1 is decrease in size.
  // scale change is the delta in change
  double scale_change = std::abs(scale_ratio - 1.0);

  bool large_scale_change = scale_change > 0.8;

  bool need_new_keyframe =
      distribution_degraded || coverage_lost || large_scale_change;

  // need at least some detections to be a good keyframe
  if (num_keypoints < 10) {
    need_new_keyframe = false;
  }

  // // but also need at least some initial points
  // if (all_m_L_points_.size() < 10) {
  //   need_new_keyframe = false;
  // }

  LOG(INFO) << "KF stats j=" << frame->getObjectId() << " cov " << coverage
            << " scale_change " << scale_change << " shape_score "
            << shape_score;

  return need_new_keyframe;
}

void AyncVO::markReadyButInvalidAndNotify() {
  {
    std::lock_guard<std::mutex> lock(vo_mutex);
    vo_ready = true;
    vo_valid = false;
  }
  vo_cv.notify_all();
}

void AyncVO::markReadyAndValidAndNotify(const gtsam::Pose3& pose) {
  {
    std::lock_guard<std::mutex> lock(vo_mutex);
    vo_ready = true;
    vo_valid = true;
    *vo = pose;
  }
  vo_cv.notify_all();
}

std::ostream& operator<<(std::ostream& os,
                         const VioMotionPropagation::Source& source) {
  static const std::unordered_map<VioMotionPropagation::Source, std::string>
      map = {{VioMotionPropagation::Source::PRIOR_MOTION, "Prior Motion"},
             {VioMotionPropagation::Source::IMU, "IMU"}};
  os << map.at(source);
  return os;
}

}  // namespace dyno2
