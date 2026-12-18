#include "dynosam_nn/trackers/ObjectBoxPredictor.hpp"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace dyno {

namespace {

double median(std::vector<double> values) {
  CHECK(!values.empty());
  const size_t mid = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + mid, values.end());
  return values[mid];
}

// median and median absolute deviation of one pixel coordinate
std::pair<double, double> medianAndSpread(const std::vector<double>& values) {
  const double m = median(values);
  std::vector<double> deviations;
  deviations.reserve(values.size());
  for (double v : values) {
    deviations.push_back(std::abs(v - m));
  }
  return {m, median(deviations)};
}

}  // namespace

gtsam::Pose3 predictObjectPose(const ObjectTrackingPrior::Object& object,
                               Timestamp timestamp) {
  const Timestamp dt = timestamp - object.timestamp;
  CHECK(!dt.isNegative()) << "Cannot predict an object pose back in time";
  return object.L_W * gtsam::Pose3::Expmap(object.twist_L * dt.seconds());
}

std::map<size_t, Keypoint> projectLandmarks(const Camera& camera,
                                            const gtsam::Pose3& X_W,
                                            const gtsam::Pose3& L_W,
                                            const gtsam::Point3Vector& m_L) {
  // object frame -> camera frame
  const gtsam::Pose3 X_C_L = X_W.inverse() * L_W;

  std::map<size_t, Keypoint> pixels;
  for (size_t i = 0; i < m_L.size(); i++) {
    const gtsam::Point3 m_C = X_C_L * m_L[i];
    // in front of the camera only (projecting behind it is meaningless)
    if (m_C.z() <= 0.0) {
      continue;
    }
    Keypoint pixel;
    camera.project(m_C, &pixel);
    if (camera.isKeypointContained(pixel)) {
      pixels.emplace(i, pixel);
    }
  }
  return pixels;
}

// --- (a) ---------------------------------------------------------------------

ProjectedLandmarksBoxPredictor::ProjectedLandmarksBoxPredictor(
    Camera::Ptr camera, size_t min_points)
    : camera_(CHECK_NOTNULL(camera)), min_points_(min_points) {}

std::optional<cv::Rect2f> ProjectedLandmarksBoxPredictor::predict(
    const ObjectTrackingPrior& prior, const ObjectTrackingPrior::Object& object,
    const std::optional<cv::Rect2f>& /*track_box*/) const {
  // landmarks at the predicted object and camera pose of image k
  const gtsam::Pose3 L_W_k = predictObjectPose(object, prior.timestamp);
  const std::map<size_t, Keypoint> pixels =
      projectLandmarks(*camera_, prior.X_W_k, L_W_k, object.m_L);
  if (pixels.size() < min_points_) {
    return std::nullopt;
  }

  // their bounding box
  double u_min = std::numeric_limits<double>::max(), v_min = u_min;
  double u_max = std::numeric_limits<double>::lowest(), v_max = u_max;
  for (const auto& [index, pixel] : pixels) {
    u_min = std::min(u_min, pixel.x());
    u_max = std::max(u_max, pixel.x());
    v_min = std::min(v_min, pixel.y());
    v_max = std::max(v_max, pixel.y());
  }
  return cv::Rect2f(static_cast<float>(u_min), static_cast<float>(v_min),
                    static_cast<float>(u_max - u_min),
                    static_cast<float>(v_max - v_min));
}

// --- (b) ---------------------------------------------------------------------

MotionShiftedBoxPredictor::MotionShiftedBoxPredictor(Camera::Ptr camera,
                                                     size_t min_points)
    : camera_(CHECK_NOTNULL(camera)), min_points_(min_points) {}

std::optional<cv::Rect2f> MotionShiftedBoxPredictor::predict(
    const ObjectTrackingPrior& prior, const ObjectTrackingPrior::Object& object,
    const std::optional<cv::Rect2f>& track_box) const {
  if (!track_box) {
    return std::nullopt;
  }

  // landmarks at the last estimate and at the prediction for image k
  const gtsam::Pose3 L_W_k = predictObjectPose(object, prior.timestamp);
  const std::map<size_t, Keypoint> pixels_last =
      projectLandmarks(*camera_, object.X_W, object.L_W, object.m_L);
  const std::map<size_t, Keypoint> pixels_k =
      projectLandmarks(*camera_, prior.X_W_k, L_W_k, object.m_L);

  // pixel coordinates of the landmarks visible at both times
  std::vector<double> u_last, v_last, u_k, v_k;
  for (const auto& [index, pixel_last] : pixels_last) {
    const auto it = pixels_k.find(index);
    if (it == pixels_k.end()) {
      continue;
    }
    u_last.push_back(pixel_last.x());
    v_last.push_back(pixel_last.y());
    u_k.push_back(it->second.x());
    v_k.push_back(it->second.y());
  }
  if (u_last.size() < min_points_) {
    return std::nullopt;
  }

  // shift: change of the median position; scale: change of the spread
  const auto [mu_last, su_last] = medianAndSpread(u_last);
  const auto [mv_last, sv_last] = medianAndSpread(v_last);
  const auto [mu_k, su_k] = medianAndSpread(u_k);
  const auto [mv_k, sv_k] = medianAndSpread(v_k);
  const double spread_last = su_last + sv_last;
  const double spread_k = su_k + sv_k;
  const double scale = spread_last > 0.0 ? spread_k / spread_last : 1.0;

  // the track box, moved and scaled about its centre
  const double cu = track_box->x + 0.5 * track_box->width + (mu_k - mu_last);
  const double cv = track_box->y + 0.5 * track_box->height + (mv_k - mv_last);
  const double width = track_box->width * scale;
  const double height = track_box->height * scale;
  return cv::Rect2f(static_cast<float>(cu - 0.5 * width),
                    static_cast<float>(cv - 0.5 * height),
                    static_cast<float>(width), static_cast<float>(height));
}

}  // namespace dyno
