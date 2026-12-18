#pragma once

#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "dynosam_nn/trackers/FactorGraphObjectTracker.hpp"

namespace dyno2 {

/**
 * @brief Factor-graph object tracker with a 3D dynamics term: prototype.
 *
 * For every hypothesis "detection d is track j" (track j with an estimated
 * state in the prior), j's pose in image k is estimated from d and compared
 * with j's own motion history:
 * 1. As the frontend's object odometry: features detected in j's matched mask
 *    at t_e (image of j's last estimate), with 3D points measured from the
 *    depth image at t_e (camera frame t_e), are tracked into image k by
 *    optical flow.
 * 2. d's mask selects the tracked features ("d is j"); P3P RANSAC exactly as
 *    Frontend::solve3d2dRansac for objects (Kneip, 2 px, 100 iterations,
 *    > 10 inliers and inlier ratio > 0.6) gives camera k in camera frame t_e,
 *    hence j's pose relative to camera k. (The frontend's FlowRefinement
 *    is not reproduced; step 3 refines instead.)
 * 3. The pose is refined with the inlier reprojections and d's box: the
 *    motion-shift box of j evaluated at that pose must fit d's bounding box.
 * 4. Dynamics: the implied body twist Log(L_W_te^-1 L_W_k) / dt against j's
 *    estimated twist, as a Student-t penalty (0 at no deviation), added to the
 *    association log-likelihood of the pair; the 2D box term is unchanged.
 * Pairs with too few points get no dynamics term (0).
 *
 * Duplicates frontend code (optical flow, 3D-2D RANSAC) so it can live in the
 * tracker without changing the frontend order; not the intended final design.
 */
class DynamicsObjectTracker : public dyno::FactorGraphObjectTracker {
 public:
  DYNO_POINTER_TYPEDEFS(DynamicsObjectTracker)

  struct DynamicsParams {
    //! fewest of j's tracked points in d's mask to estimate j's pose
    size_t min_points{11};
    //! RANSAC as Frontend::solve3d2dRansac for objects: more than
    //! min_inliers inliers and an inlier ratio above min_inlier_ratio
    size_t min_inliers{10};
    double min_inlier_ratio{0.6};
    //! RANSAC inlier reprojection error [px] (do_ransac_threshold_3d_2d_)
    double ransac_reprojection_px{2.0};
    int ransac_iterations{100};
    //! features detected per matched mask (goodFeaturesToTrack)
    int max_features{150};
    //! reprojection noise in the refinement [px]
    double sigma_px{2.0};
    //! detection box noise in the refinement, relative to the box size
    //! [u/w, v/h, w/w, h/h] (one-frame fit of the box likelihood)
    double sigma_box[4]{0.0416, 0.0108, 0.077, 0.0331};
    //! scale of the implied minus estimated twist [omega (rad/s); v (m/s)] in
    //! the object frame: robust std over one-frame matches on USYD-4D
    //! mpt_5p_5 (PnP pose noise of people dominates; used for all horizons)
    double sigma_twist[6]{0.391, 1.004, 0.383, 0.823, 0.369, 0.874};
    //! score the angular velocity residual too (default: linear only)
    bool use_angular{false};
    double student_nu{4.0};
    //! objects whose last estimate is older than this get no dynamics term [s]
    double max_horizon{0.4};
    //! images (and masks) kept per track
    size_t history_size{8};
  };

  DynamicsObjectTracker(dyno::Camera::Ptr camera,
                        dyno::ObjectBoxPredictor::Ptr predictor,
                        const Params& params,
                        const DynamicsParams& dynamics_params,
                        const std::string& debug_output_folder = "");

  using dyno::FactorGraphObjectTracker::track;

  /**
   * @brief Tracks, keeping image k and the matched masks for the dynamics
   * term of later images.
   */
  std::vector<dyno::TrackedObjectDetection> track(
      const std::vector<dyno::ObjectDetection>& detections,
      const dyno::ObjectTrackingPrior& prior, const cv::Mat& depth,
      const cv::Mat& rgb) override;

  /**
   * @brief The base tracker's debug output plus dynamics.csv: one row per
   * (detection, track) pair with an estimated pose.
   */
  void writeDebugOutput(const cv::Mat& rgb) override;

  //! One hypothesis' estimate, for debugging
  struct PairEstimate {
    size_t detection_index;
    dyno::ObjectId track_id;
    size_t num_tracked;
    size_t num_in_mask;
    size_t num_inliers;
    //! implied minus estimated twist [omega; v]
    gtsam::Vector6 twist_residual;
    double dt;
    double loglik;
    //! debug: RANSAC pose, refined pose, motion-model prediction (L_W_k)
    gtsam::Pose3 L_W_k_ransac;
    gtsam::Pose3 L_W_k_refined;
    gtsam::Pose3 L_W_k_predicted;
    //! debug: share of j's landmarks projected at t_e inside j's mask at t_e
    double in_mask_fraction_te{0.0};
  };
  //! debug: each prior object's last estimate (to compare the PnP poses with)
  struct PriorEstimate {
    dyno::ObjectId track_id;
    dyno::Timestamp timestamp;
    gtsam::Pose3 L_W;
  };

 protected:
  std::vector<std::vector<double>> extraLogLikelihood(
      const std::vector<dyno::ObjectDetection>& detections,
      const std::vector<dyno::ObjectId>& track_ids,
      const std::vector<dyno::FactorGraphAssociation::Object>& objects,
      const dyno::ObjectTrackingPrior& prior) override;

 private:
  //! j's features tracked from image t_e into image k
  struct TrackedLandmarks {
    std::vector<gtsam::Point3> points_C_te;  //!< measured, camera frame t_e
    std::vector<cv::Point2f> pixels_k;
  };

  std::optional<TrackedLandmarks> trackLandmarks(
      const dyno::ObjectTrackingPrior::Object& object, dyno::ObjectId track_id,
      const dyno::ObjectTrackingPrior& prior) const;

  //! j's pose L_W_k if d is j, or nothing; fills the counts of estimate
  std::optional<gtsam::Pose3> estimatePose(
      const TrackedLandmarks& tracked, const dyno::ObjectDetection& detection,
      const dyno::ObjectTrackingPrior::Object& object,
      const std::optional<cv::Rect2f>& box_te,
      const dyno::ObjectTrackingPrior& prior, PairEstimate& estimate) const;

  //! the motion-shift box of the object at pose L_W_k in image k
  std::optional<cv::Rect2f> boxAtPose(
      const dyno::ObjectTrackingPrior::Object& object,
      const gtsam::Pose3& L_W_k, const cv::Rect2f& box_te,
      const dyno::ObjectTrackingPrior& prior) const;

  //! Student-t penalty of the implied vs estimated twist (0 at no deviation)
  double dynamicsLogLikelihood(const gtsam::Vector6& twist_residual,
                               double dt) const;

  DynamicsParams dynamics_params_;
  std::string debug_folder_;
  //! grey images by time
  std::map<dyno::Timestamp, cv::Mat> images_;
  //! grey image k, set by track before the base tracker runs
  cv::Mat image_k_;
  //! each track's matched detection mask and box by time
  struct MatchedDetection {
    cv::Mat mask;
    cv::Rect2f box;
    //! features in the mask with depth: pixel and 3D point in camera frame
    std::vector<cv::Point2f> pixels;
    std::vector<gtsam::Point3> points_C;
  };
  std::unordered_map<int, std::map<dyno::Timestamp, MatchedDetection>> matched_;
  std::vector<PairEstimate> last_estimates_;
  std::vector<PriorEstimate> last_prior_estimates_;
  //! set by trackLandmarks for the debug output
  mutable double in_mask_fraction_te_{0.0};
  std::ofstream prior_csv_;
  dyno::FrameId last_frame_id_{0};
  dyno::Timestamp last_timestamp_{};
  //! debug: predicted camera pose of the last image
  gtsam::Pose3 last_X_W_k_{};
  std::ofstream dynamics_csv_;
};

}  // namespace dyno2
