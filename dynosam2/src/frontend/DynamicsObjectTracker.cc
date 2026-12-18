#include "dynosam2/frontend/DynamicsObjectTracker.hpp"

#include <glog/logging.h>

#include <cmath>
#include <filesystem>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <opengv/absolute_pose/CentralAbsoluteAdapter.hpp>
#include <opengv/absolute_pose/methods.hpp>
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/absolute_pose/AbsolutePoseSacProblem.hpp>

#include "dynosam_common/utils/GtsamUtils.hpp"
#include "dynosam_common/utils/TimingStats.hpp"

namespace dyno2 {

namespace {

using dyno::ObjectId;
using dyno::ObjectTrackingPrior;

bool insideMask(const cv::Mat& mask, const cv::Point2f& p) {
  const int u = static_cast<int>(std::lround(p.x));
  const int v = static_cast<int>(std::lround(p.y));
  return u >= 0 && v >= 0 && u < mask.cols && v < mask.rows &&
         mask.at<uchar>(v, u) > 0;
}

// opengv RANSAC threshold for a reprojection error (as Frontend.cc)
double openGvThreshold(double reprojection_px, const dyno::Camera& camera) {
  const auto& params = camera.getParams();
  const double focal = 0.5 * (params.fx() + params.fy());
  return 1.0 - std::cos(std::atan(std::sqrt(2.0) * reprojection_px / focal));
}

}  // namespace

DynamicsObjectTracker::DynamicsObjectTracker(
    dyno::Camera::Ptr camera, dyno::ObjectBoxPredictor::Ptr predictor,
    const Params& params, const DynamicsParams& dynamics_params,
    const std::string& debug_output_folder)
    : dyno::FactorGraphObjectTracker(camera, predictor, params,
                                     debug_output_folder),
      dynamics_params_(dynamics_params),
      debug_folder_(debug_output_folder) {}

std::vector<dyno::TrackedObjectDetection> DynamicsObjectTracker::track(
    const std::vector<dyno::ObjectDetection>& detections,
    const ObjectTrackingPrior& prior, const cv::Mat& depth,
    const cv::Mat& rgb) {
  // image k, used by extraLogLikelihood during the base tracker's update
  if (rgb.channels() == 3) {
    cv::cvtColor(rgb, image_k_, cv::COLOR_BGR2GRAY);
  } else {
    image_k_ = rgb.clone();
  }
  last_estimates_.clear();
  last_frame_id_ = prior.frame_id;
  last_timestamp_ = prior.timestamp;
  last_X_W_k_ = prior.X_W_k;

  const std::vector<dyno::TrackedObjectDetection> tracked =
      dyno::FactorGraphObjectTracker::track(detections, prior, depth);

  // keep image k and each track's matched detection for later images
  const auto trim = [&](auto& history) {
    while (history.size() > dynamics_params_.history_size) {
      history.erase(history.begin());
    }
  };
  images_[prior.timestamp] = image_k_;
  trim(images_);
  const DebugFrame& frame = lastDebugFrame();
  const auto& K = camera_->getParams();
  for (size_t d = 0; d < detections.size(); d++) {
    const int id = static_cast<int>(frame.detection_track[d]);
    if (id <= 0) continue;
    MatchedDetection matched{
        detections[d].mask, cv::Rect2f(detections[d].bounding_box), {}, {}};
    // features in the mask with a measured depth (as the frontend's object
    // features and their lmks_C)
    if (!depth.empty() && !detections[d].mask.empty()) {
      std::vector<cv::Point2f> corners;
      cv::goodFeaturesToTrack(image_k_, corners, dynamics_params_.max_features,
                              0.01, 5.0, detections[d].mask);
      for (const cv::Point2f& c : corners) {
        const double z =
            depth.at<double>(static_cast<int>(c.y), static_cast<int>(c.x));
        if (!std::isfinite(z) || z <= 0.0) continue;
        matched.pixels.push_back(c);
        matched.points_C.emplace_back((c.x - K.cu()) / K.fx() * z,
                                      (c.y - K.cv()) / K.fy() * z, z);
      }
    }
    auto& history = matched_[id];
    history[prior.timestamp] = std::move(matched);
    trim(history);
  }
  // forget tracks that were deleted
  for (auto it = matched_.begin(); it != matched_.end();) {
    const bool exists = std::any_of(
        tracks().begin(), tracks().end(),
        [&](const Track& t) { return static_cast<int>(t.id) == it->first; });
    it = exists ? std::next(it) : matched_.erase(it);
  }
  return tracked;
}

std::optional<DynamicsObjectTracker::TrackedLandmarks>
DynamicsObjectTracker::trackLandmarks(const ObjectTrackingPrior::Object& object,
                                      ObjectId track_id,
                                      const ObjectTrackingPrior& prior) const {
  // the image and j's matched mask at j's last estimate, recent enough
  const double dt = (prior.timestamp - object.timestamp).seconds();
  if (dt <= 0.0 || dt > dynamics_params_.max_horizon) return std::nullopt;
  const auto image_te = images_.find(object.timestamp);
  const auto matched = matched_.find(static_cast<int>(track_id));
  if (image_te == images_.end() || matched == matched_.end()) {
    return std::nullopt;
  }
  const auto detection_te = matched->second.find(object.timestamp);
  if (detection_te == matched->second.end()) return std::nullopt;
  const std::vector<cv::Point2f>& pixels_te = detection_te->second.pixels;
  in_mask_fraction_te_ = 1.0;
  if (pixels_te.size() < dynamics_params_.min_points) return std::nullopt;

  // optical flow t_e -> k, with a forward-backward check
  std::vector<cv::Point2f> pixels_k, pixels_back;
  std::vector<uchar> status, status_back;
  std::vector<float> error;
  const cv::Size window(21, 21);
  cv::calcOpticalFlowPyrLK(image_te->second, image_k_, pixels_te, pixels_k,
                           status, error, window, 3);
  cv::calcOpticalFlowPyrLK(image_k_, image_te->second, pixels_k, pixels_back,
                           status_back, error, window, 3);

  TrackedLandmarks tracked;
  const cv::Rect image(0, 0, image_k_.cols, image_k_.rows);
  for (size_t i = 0; i < pixels_te.size(); i++) {
    if (!status[i] || !status_back[i]) continue;
    if (cv::norm(pixels_back[i] - pixels_te[i]) > 1.0) continue;
    if (!image.contains(cv::Point(pixels_k[i]))) continue;
    tracked.points_C_te.push_back(detection_te->second.points_C[i]);
    tracked.pixels_k.push_back(pixels_k[i]);
  }
  if (tracked.pixels_k.size() < dynamics_params_.min_points) {
    return std::nullopt;
  }
  return tracked;
}

std::optional<cv::Rect2f> DynamicsObjectTracker::boxAtPose(
    const ObjectTrackingPrior::Object& object, const gtsam::Pose3& L_W_k,
    const cv::Rect2f& box_te, const ObjectTrackingPrior& prior) const {
  // the motion-shift predictor with the twist that moves L_W to L_W_k
  const double dt = (prior.timestamp - object.timestamp).seconds();
  ObjectTrackingPrior::Object moved = object;
  moved.twist_L = gtsam::Pose3::Logmap(object.L_W.between(L_W_k)) / dt;
  return predictor_->predict(prior, moved, box_te);
}

std::optional<gtsam::Pose3> DynamicsObjectTracker::estimatePose(
    const TrackedLandmarks& tracked, const dyno::ObjectDetection& detection,
    const ObjectTrackingPrior::Object& object,
    const std::optional<cv::Rect2f>& box_te, const ObjectTrackingPrior& prior,
    PairEstimate& estimate) const {
  // "d is j": j's tracked points inside d's mask
  std::vector<size_t> selected;
  for (size_t i = 0; i < tracked.pixels_k.size(); i++) {
    if (insideMask(detection.mask, tracked.pixels_k[i])) selected.push_back(i);
  }
  estimate.num_in_mask = selected.size();
  if (selected.size() < dynamics_params_.min_points) return std::nullopt;

  // P3P RANSAC (as the frontend): points in camera frame t_e, bearings in k
  const auto& K = camera_->getParams();
  const auto compute_bearing = [&](const cv::Point2f& p) {
    return gtsam::Vector3((p.x - K.cu()) / K.fx(), (p.y - K.cv()) / K.fy(), 1.0)
        .normalized();
  };
  opengv::bearingVectors_t bearings;
  opengv::points_t points;
  for (const size_t i : selected) {
    const cv::Point2f& p = tracked.pixels_k[i];
    bearings.push_back(compute_bearing(p));
    points.push_back(tracked.points_C_te[i]);
  }
  using AbsolutePoseProblem =
      opengv::sac_problems::absolute_pose::AbsolutePoseSacProblem;
  opengv::absolute_pose::CentralAbsoluteAdapter adapter(bearings, points);
  opengv::sac::Ransac<AbsolutePoseProblem> ransac;
  ransac.sac_model_ = std::make_shared<AbsolutePoseProblem>(
      adapter, AbsolutePoseProblem::KNEIP);
  ransac.threshold_ =
      openGvThreshold(dynamics_params_.ransac_reprojection_px, *camera_);
  ransac.max_iterations_ = dynamics_params_.ransac_iterations;
  ransac.computeModel(0);
  // acceptance as Frontend::solve3d2dRansac
  estimate.num_inliers = ransac.inliers_.size();
  if (!(ransac.inliers_.size() > dynamics_params_.min_inliers &&
        static_cast<double>(ransac.inliers_.size()) / selected.size() >
            dynamics_params_.min_inlier_ratio)) {
    return std::nullopt;
  }

  // object pose: camera k in the frame of the points (camera t_e, object
  // frozen) gives the object relative to camera k. Equal to the frontend's
  // L_W_j = (X_W_j G_i_ij X_W_i^-1) L_W_i with G_i_ij = T_Cte_Ck^-1.
  const gtsam::Pose3 T_Cte_Ck =
      dyno::utils::openGvTfToGtsamPose3(ransac.model_coefficients_);
  const gtsam::Pose3 T_Cte_L = object.X_W.inverse() * object.L_W;
  const gtsam::Pose3 L_W_k0 = prior.X_W_k * T_Cte_Ck.inverse() * T_Cte_L;
  const gtsam::Pose3 T_L_Cte = T_Cte_L.inverse();

  // refine with the inlier reprojections and d's box (Gauss-Newton with
  // numeric derivatives, perturbing L_W_k on the right)
  const auto& cp = camera_->getParams();
  const gtsam::Pose3 X_k_W = prior.X_W_k.inverse();
  const cv::Rect2f box_d(detection.bounding_box);
  const auto residuals = [&](const gtsam::Pose3& L_W_k) {
    std::vector<double> r;
    for (const int inlier : ransac.inliers_) {
      const size_t i = selected[static_cast<size_t>(inlier)];
      const gtsam::Point3 p_C =
          X_k_W * L_W_k * (T_L_Cte * tracked.points_C_te[i]);
      const double z = std::max(p_C.z(), 1e-3);
      r.push_back((cp.fx() * p_C.x() / z + cp.cu() - tracked.pixels_k[i].x) /
                  dynamics_params_.sigma_px);
      r.push_back((cp.fy() * p_C.y() / z + cp.cv() - tracked.pixels_k[i].y) /
                  dynamics_params_.sigma_px);
    }
    std::optional<cv::Rect2f> b;
    if (box_te) b = boxAtPose(object, L_W_k, *box_te, prior);
    if (b && b->width > 1.0f && b->height > 1.0f) {
      const double* s = dynamics_params_.sigma_box;
      r.push_back(((box_d.x + 0.5 * box_d.width) - (b->x + 0.5 * b->width)) /
                  (b->width * s[0]));
      r.push_back(((box_d.y + 0.5 * box_d.height) - (b->y + 0.5 * b->height)) /
                  (b->height * s[1]));
      r.push_back((box_d.width - b->width) / (b->width * s[2]));
      r.push_back((box_d.height - b->height) / (b->height * s[3]));
    } else {
      r.insert(r.end(), 4, 0.0);
    }
    return Eigen::Map<const Eigen::VectorXd>(r.data(), r.size()).eval();
  };

  estimate.L_W_k_ransac = L_W_k0;
  gtsam::Pose3 L_W_k = L_W_k0;
  Eigen::VectorXd r = residuals(L_W_k);
  for (int iteration = 0; iteration < 4; iteration++) {
    // numeric Jacobian
    Eigen::MatrixXd J(r.size(), 6);
    constexpr double kStep = 1e-4;
    for (int c = 0; c < 6; c++) {
      gtsam::Vector6 delta = gtsam::Vector6::Zero();
      delta(c) = kStep;
      J.col(c) =
          (residuals(L_W_k.compose(gtsam::Pose3::Expmap(delta))) - r) / kStep;
    }
    // damped step, kept if the cost decreases
    Eigen::MatrixXd H = J.transpose() * J;
    H.diagonal() *= 1.0 + 1e-2;
    const gtsam::Vector6 step = -H.ldlt().solve(J.transpose() * r);
    const gtsam::Pose3 candidate = L_W_k.compose(gtsam::Pose3::Expmap(step));
    const Eigen::VectorXd r_candidate = residuals(candidate);
    if (r_candidate.squaredNorm() >= r.squaredNorm()) break;
    L_W_k = candidate;
    r = r_candidate;
  }
  estimate.L_W_k_refined = L_W_k;
  return L_W_k;
}

double DynamicsObjectTracker::dynamicsLogLikelihood(
    const gtsam::Vector6& twist_residual, double dt) const {
  (void)dt;
  const DynamicsParams& p = dynamics_params_;
  double loglik = 0.0;
  // linear velocity only (indices 3..5) unless the angular part is enabled
  for (int i = p.use_angular ? 0 : 3; i < 6; i++) {
    const double t = twist_residual(i) / p.sigma_twist[i];
    loglik -= 0.5 * (p.student_nu + 1.0) * std::log1p(t * t / p.student_nu);
  }
  return loglik;
}

std::vector<std::vector<double>> DynamicsObjectTracker::extraLogLikelihood(
    const std::vector<dyno::ObjectDetection>& detections,
    const std::vector<ObjectId>& track_ids,
    const std::vector<dyno::FactorGraphAssociation::Object>& objects,
    const ObjectTrackingPrior& prior) {
  dyno::utils::ChronoTimingStats timer("object_tracker.dynamics");
  std::vector<std::vector<double>> extra(
      detections.size(), std::vector<double>(objects.size(), 0.0));
  if (image_k_.empty()) return extra;
  last_prior_estimates_.clear();
  for (const auto& [id, object] : prior.objects) {
    last_prior_estimates_.push_back({id, object.timestamp, object.L_W});
  }

  for (size_t j = 0; j < track_ids.size(); j++) {
    // tracks with an estimated state only
    const auto state = prior.objects.find(track_ids[j]);
    if (state == prior.objects.end()) continue;
    const ObjectTrackingPrior::Object& object = state->second;
    const std::optional<TrackedLandmarks> tracked =
        trackLandmarks(object, track_ids[j], prior);
    if (!tracked) continue;
    const double in_mask_fraction_te = in_mask_fraction_te_;

    // j's matched box at t_e (for the box term at the hypothesised pose)
    std::optional<cv::Rect2f> box_te;
    const auto& history = matched_.at(static_cast<int>(track_ids[j]));
    const auto it = history.find(object.timestamp);
    if (it != history.end()) box_te = it->second.box;

    const double dt = (prior.timestamp - object.timestamp).seconds();
    for (size_t d = 0; d < detections.size(); d++) {
      PairEstimate estimate{d,
                            track_ids[j],
                            tracked->pixels_k.size(),
                            0,
                            0,
                            gtsam::Vector6::Zero(),
                            dt,
                            0.0};
      estimate.L_W_k_predicted =
          dyno::predictObjectPose(object, prior.timestamp);
      estimate.in_mask_fraction_te = in_mask_fraction_te;
      const std::optional<gtsam::Pose3> L_W_k = estimatePose(
          *tracked, detections[d], object, box_te, prior, estimate);
      if (L_W_k) {
        // implied body twist against j's estimated twist
        estimate.twist_residual =
            gtsam::Pose3::Logmap(object.L_W.between(*L_W_k)) / dt -
            object.twist_L;
        estimate.loglik = dynamicsLogLikelihood(estimate.twist_residual, dt);
        extra[d][j] = estimate.loglik;
      }
      if (estimate.num_in_mask > 0) last_estimates_.push_back(estimate);
    }
  }
  return extra;
}

void DynamicsObjectTracker::writeDebugOutput(const cv::Mat& rgb) {
  dyno::FactorGraphObjectTracker::writeDebugOutput(rgb);
  if (debug_folder_.empty()) return;
  if (!dynamics_csv_.is_open()) {
    dynamics_csv_.open(std::filesystem::path(debug_folder_) / "dynamics.csv");
    dynamics_csv_ << "frame_id,timestamp_ns,detection_index,track_id,"
                     "num_tracked,num_in_mask,num_inliers,dt,"
                     "r_wx,r_wy,r_wz,r_vx,r_vy,r_vz,loglik,in_mask_fraction_te";
    for (const char* p : {"ransac", "refined", "predicted"}) {
      for (const char* c : {"tx", "ty", "tz", "rx", "ry", "rz"}) {
        dynamics_csv_ << "," << p << "_" << c;
      }
    }
    dynamics_csv_ << "\n";
    prior_csv_.open(std::filesystem::path(debug_folder_) / "prior_poses.csv");
    prior_csv_ << "frame_id,track_id,estimate_timestamp_ns,tx,ty,tz,rx,ry,rz,"
                  "X_W_k_tx,X_W_k_ty,X_W_k_tz,X_W_k_rx,X_W_k_ry,X_W_k_rz\n";
  }
  const auto pose_csv = [](std::ostream& os, const gtsam::Pose3& T) {
    const gtsam::Vector3 r = gtsam::Rot3::Logmap(T.rotation());
    os << "," << T.x() << "," << T.y() << "," << T.z() << "," << r(0) << ","
       << r(1) << "," << r(2);
  };
  for (const PriorEstimate& p : last_prior_estimates_) {
    prior_csv_ << static_cast<size_t>(last_frame_id_) << ","
               << static_cast<int>(p.track_id) << ","
               << p.timestamp.nanoseconds();
    pose_csv(prior_csv_, p.L_W);
    pose_csv(prior_csv_, last_X_W_k_);
    prior_csv_ << "\n";
  }
  prior_csv_.flush();
  for (const PairEstimate& e : last_estimates_) {
    dynamics_csv_ << static_cast<size_t>(last_frame_id_) << ","
                  << last_timestamp_.nanoseconds() << "," << e.detection_index
                  << "," << static_cast<int>(e.track_id) << "," << e.num_tracked
                  << "," << e.num_in_mask << "," << e.num_inliers << ","
                  << e.dt;
    for (int i = 0; i < 6; i++) dynamics_csv_ << "," << e.twist_residual(i);
    dynamics_csv_ << "," << e.loglik << "," << e.in_mask_fraction_te;
    pose_csv(dynamics_csv_, e.L_W_k_ransac);
    pose_csv(dynamics_csv_, e.L_W_k_refined);
    pose_csv(dynamics_csv_, e.L_W_k_predicted);
    dynamics_csv_ << "\n";
  }
  dynamics_csv_.flush();
}

}  // namespace dyno2
