#pragma once

#include <condition_variable>
#include <optional>

#include "dynosam2/common/Parameters.hpp"
#include "dynosam2/estimator/DoGraph.hpp"
#include "dynosam2/estimator/GraphStager.hpp"
#include "dynosam2/estimator/ImuError.hpp"
#include "dynosam2/estimator/SlamBackend.hpp"
#include "dynosam2/estimator/VioGraph.hpp"
#include "dynosam2/frontend/FeatureTracker.hpp"
#include "dynosam2/frontend/Frame.hpp"
#include "dynosam2/frontend/MatchingAdaptor.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_sensors/Camera.hpp"
#include "dynosam_sensors/ImuMeasurements.hpp"

namespace dyno2 {

struct AyncVO {
  std::mutex vo_mutex;
  std::condition_variable vo_cv;
  gtsam::Pose3* vo;
  bool vo_ready{false};
  bool vo_valid{false};

  void markReadyButInvalidAndNotify();
  void markReadyAndValidAndNotify(const gtsam::Pose3& pose);
};

/// @brief Helper struct for motion propagation
struct VioMotionPropagation {
  bool success{false};
  //! Predicted pose and velocity of frame k in W
  PoseVelocity3 predicted_pv;
  //! Predicted relative pose T_km1_k (k expressed in k-1) with its covariance
  RelativePoseError::Ptr relative_pose;
  //! IMU preintegration over k-1 -> k (nullptr when there is no IMU)
  ImuError::Ptr imu_error;

  enum Source { PRIOR_MOTION = 0, IMU = 1 };
  Source source;
};

std::ostream& operator<<(std::ostream& os,
                         const VioMotionPropagation::Source& source);

/// A match of a frame keypoint (by index) to a map landmark
struct VioMapMatch {
  //! Index of the matched keypoint in the current frame
  Index keypoint_index;
  dyno::TrackletId landmark_id;
  int hamming_distance;
};

class Frontend {
 public:
  DYNO_POINTER_TYPEDEFS(Frontend)

  Frontend(const FrontendParameters& parameters,
           const DebugParams& debug_params, dyno::Camera::Ptr camera);
  ~Frontend() = default;

  // prpogate IMU

  // TODO: eventually R_k_km1 should become a full prediction for all objects!
  void detectAndTrack(FeatureBlockContainer*& features_out,
                      dyno::ObjectDetectionResult& object_detection_out,
                      dyno::ImageContainer::Ptr container_in_out,
                      const gtsam::Rot3& R_k_km1,
                      const dyno::ObjectTrackingPrior& tracking_prior = {});

  void solveVisualOdometry(VioGraphEstimator& estimator, VioStager& stager,
                           FeatureBlockContainer& features,
                           FeatureBlockGeometry& geometry,
                           AyncVO& async_context,
                           std::vector<FrameId>& frames_updated,
                           std::vector<TrackletId>& correspondences,
                           bool& success, const ImageContainer& image_container,
                           const VioMotionPropagation& T_k_km1_propagated,
                           std::optional<VioMapMatchingResult>& map_matching);

  void solveObjectOdometry(
      ObjectId object_id, const VioGraphEstimator& vo_estimator,
      const EstimationParameters& params, const ImageContainer& image_container,
      DoGraphEstimator& estimator, DoStager& stager,
      FeatureBlockContainer& features, FeatureBlockGeometry& geometry,
      AyncVO& async_context, std::vector<FrameId>& frames_updated,
      std::vector<TrackletId>& correspondences, uchar& success);

  inline bool isVioInitalised() const {
    return vi_tracking_condition_.is_initalized;
  }

  /**
   * @brief Attempt to the next pose (k) given the current motion.
   * The motion may either come from IMU measurements (between the last state
   * and the current state k) or a constant motion model will be applied.
   *
   * @param frame_id
   * @param timestamp
   * @param estimator
   * @param imu_measurements
   * @param constant_motion_max_dt dyno::Timestamp If using constant motion
   * propagation, what is the maximum dt we accept to do the propagation
   * @return VioMotionPropagation
   */
  static VioMotionPropagation predictFromMotion(
      const dyno::FrameId frame_id, const dyno::Timestamp timestamp,
      const VioGraphEstimator& estimator,
      const ImuMeasurements& imu_measurements,
      const dyno::Timestamp constant_motion_max_dt =
          dyno::Timestamp(std::chrono::seconds(2)));

 private:
  /**
   * @brief Re-associate new tracks of a new keyframe (not yet set as a
   * keyframe, with descriptors) with landmarks of the support views
   * (VioGraph::supportViews: the local keyframes plus the recent and spatial
   * support views) that optical flow lost: project the landmarks with the
   * frame's pose, compare descriptors with the untracked keypoints nearby
   * (ratio test, one-to-one), then verify the matches with a P3P RANSAC.
   * Logs statistics per keyframe. A matched track takes the landmark's id in
   * the frames of the next BA; merged_lmks maps the new track's id to the
   * landmark's id. map_matching records what was re-found (for
   * visualisation): always filled, empty when nothing was re-found.
   */
  void matchToVioMap(
      VioGraphEstimator& estimator, VioStager& stager,
      const ImageContainer& container, ViFrame::Ptr frame,
      std::unordered_map<dyno::TrackletId, dyno::TrackletId>& merged_lmks,
      VioMapMatchingResult& map_matching);

  /// Map matching verification: the matches consistent with one camera pose,
  /// by a P3P RANSAC over the matched landmarks (world) and keypoint
  /// bearings. Returns the inlier matches, or none when there are too few
  /// matches or too few inliers (the set is then not trusted).
  std::vector<VioMapMatch> verifyMapMatches(
      const VioGraphEstimator& estimator, const ViFrame& frame,
      const std::vector<VioMapMatch>& matches,
      const std::unordered_map<dyno::TrackletId, gtsam::Point3>& landmarks_W)
      const;

  /// Rename the merged tracks (new track id -> landmark id) in the tracker
  /// state, the frame's geometry and the correspondences, and add the frame's
  /// observations of the landmarks to the BA
  void applyMapMatchMerges(
      VioGraphEstimator& estimator, VioStager& stager, ViFrame::Ptr frame,
      const std::unordered_map<dyno::TrackletId, dyno::TrackletId>& merged_lmks,
      FeatureBlockContainer& features, FeatureBlockGeometry& geometry,
      std::unordered_set<TrackletId>& correspondences) const;

  /**
   * @brief Initalise new points in the estimator by triangulation
   *
   * @param estimator
   * @param frames
   * @param frame'
   * @return size_t
   */
  size_t temporalVioTriangultion(VioGraphEstimator& estimator,
                                 VioStager& stager, ViFrame::Ptr frame);

  /**
   * @brief 3D-2D P3P (Kneip) RANSAC for the pose of the current camera in the
   * frame of the adaptor's 3D points. With known_rotation (e.g. predicted by
   * the IMU) the P3P only runs on the correspondences consistent with it
   * (knownRotationInliers), to reject more outliers.
   */
  bool solve3d2dRansac(
      gtsam::Pose3& pose, std::vector<bool>& inliers,
      FrameAbsoluteAdaptor& adaptor, double ransac_threshold,
      int max_iterations = 50,
      const std::optional<gtsam::Rot3>& known_rotation = std::nullopt) const;

  /**
   * @brief Correspondences consistent with a known rotation: RANSAC over the
   * translation only (2-point hypotheses), returning the indices (into the
   * adaptor) of the best hypothesis' inliers. Own implementation: OpenGV's
   * 2-point known-rotation solver (TWOPT/p2p) found no inliers on VIODE frames
   * where P3P accepted nearly all.
   */
  std::vector<int> knownRotationInliers(const FrameAbsoluteAdaptor& adaptor,
                                        const gtsam::Rot3& known_rotation,
                                        double ransac_threshold,
                                        int max_iterations) const;

  bool shouldBeViKeyFrame(const VioGraphEstimator& estimator,
                          ViFrame::Ptr frame) const;

  struct ObjectKeyframeMetrics {
    static void computeCovariance(const std::vector<Eigen::Vector2d>& pts,
                                  Eigen::Matrix2d& cov, Eigen::Vector2d& mean);

    static double computeCoverage(
        const std::vector<Eigen::Vector2d>& pts_ref,
        const std::vector<Eigen::Vector2d>& pts_target, double radius = 10.0);
  };

  bool shouldBeDoKeyFrame(const DoGraphEstimator& estimator,
                          DoFrame::Ptr frame) const;

 private:
  const DebugParams debug_params_;
  dyno::Camera::Ptr camera_;
  FeatureTracker feature_tracker_;
  double vio_ransac_threshold_3d_2d_;
  //! looser threshold for the consistency check with a known (e.g. IMU)
  //! rotation, which allows for error in that rotation
  double known_rotation_threshold_3d_2d_;
  double do_ransac_threshold_3d_2d_;

  struct MatchInfo {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    gtsam::Point3 m_W;
    TrackletId id{0};
    bool is_valid{false};
    double quality{0.0};
  };

  /// @brief Internal state of the ViFrontend
  struct ViTrackingCondition {
    bool tracking_lost{false};
    bool is_initalized{false};
  };
  ViTrackingCondition vi_tracking_condition_;

  cv::Ptr<cv::Feature2D> describer_;
};

}  // namespace dyno2
