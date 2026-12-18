#include "dynosam_nn/trackers/FactorGraphObjectTracker.hpp"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <opencv4/opencv2/imgcodecs.hpp>
#include <opencv4/opencv2/imgproc.hpp>
#include <sstream>

#include "dynosam_common/viz/Colour.hpp"

namespace dyno {

namespace {

using Association = FactorGraphAssociation;

byte_track::KalmanFilter::DetectBox toXyah(const cv::Rect2f& box) {
  byte_track::KalmanFilter::DetectBox xyah;
  xyah << box.x + 0.5f * box.width, box.y + 0.5f * box.height,
      box.width / box.height, box.height;
  return xyah;
}

cv::Rect2f kalmanBox(const byte_track::KalmanFilter::StateMean& mean) {
  const float h = mean(3), w = mean(2) * mean(3);
  return cv::Rect2f(mean(0) - 0.5f * w, mean(1) - 0.5f * h, w, h);
}

// fraction of box inside the image
double fractionInImage(const cv::Rect2f& box, const cv::Size& size) {
  if (box.area() <= 0.0f) return 0.0;
  const cv::Rect2f image(0.0f, 0.0f, static_cast<float>(size.width),
                         static_cast<float>(size.height));
  return (box & image).area() / box.area();
}

}  // namespace

FactorGraphObjectTracker::FactorGraphObjectTracker(
    Camera::Ptr camera, ObjectBoxPredictor::Ptr predictor, const Params& params,
    const std::string& debug_output_folder)
    : camera_(CHECK_NOTNULL(camera)),
      predictor_(CHECK_NOTNULL(predictor)),
      params_(params),
      association_([&] {
        Association::Params p = params.association;
        p.image_size = camera->getParams().imageSize();
        return p;
      }()),
      debug_output_folder_(debug_output_folder) {
  if (!debug_output_folder_.empty()) {
    std::filesystem::create_directories(debug_output_folder_);
  }
}

FactorGraphObjectTracker::FactorGraphObjectTracker(
    Camera::Ptr camera, ObjectBoxPredictor::Ptr predictor)
    : FactorGraphObjectTracker(camera, predictor, Params{}) {}

std::vector<TrackedObjectDetection> FactorGraphObjectTracker::track(
    const std::vector<ObjectDetection>& detections) {
  return track(detections, ObjectTrackingPrior{}, cv::Mat());
}

std::vector<TrackedObjectDetection> FactorGraphObjectTracker::track(
    const std::vector<ObjectDetection>& detections,
    const ObjectTrackingPrior& prior, const cv::Mat& depth,
    const cv::Mat& rgb) {
  (void)rgb;
  return track(detections, prior, depth);
}

std::vector<TrackedObjectDetection> FactorGraphObjectTracker::track(
    const std::vector<ObjectDetection>& detections,
    const ObjectTrackingPrior& prior) {
  return track(detections, prior, cv::Mat());
}

double FactorGraphObjectTracker::maskDepth(const cv::Mat& depth,
                                           const cv::Mat& mask,
                                           const cv::Rect& box,
                                           size_t min_pixels) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (depth.empty() || mask.empty()) return nan;
  CHECK_EQ(depth.type(), CV_64F);
  const cv::Rect roi = box & cv::Rect(0, 0, depth.cols, depth.rows) &
                       cv::Rect(0, 0, mask.cols, mask.rows);

  // valid depths inside the mask
  std::vector<double> values;
  for (int v = roi.y; v < roi.y + roi.height; v++) {
    for (int u = roi.x; u < roi.x + roi.width; u++) {
      if (mask.at<uchar>(v, u) == 0) continue;
      const double z = depth.at<double>(v, u);
      if (std::isfinite(z) && z > 0.0) values.push_back(z);
    }
  }
  if (values.size() < min_pixels) return nan;
  std::nth_element(values.begin(), values.begin() + values.size() / 2,
                   values.end());
  return values[values.size() / 2];
}

FactorGraphAssociation::Object FactorGraphObjectTracker::predictTrack(
    Track& track, const ObjectTrackingPrior& prior) const {
  Association::Object object;
  object.p_exist = params_.p_survive * track.p_exist;
  object.p_detect = params_.p_detect;

  // from the estimated object state, if the prior has it
  const auto it = prior.objects.find(track.id);
  if (it != prior.objects.end()) {
    const ObjectTrackingPrior::Object& state = it->second;
    std::optional<cv::Rect2f> track_box;
    const auto box = track.box_history.find(state.timestamp);
    if (box != track.box_history.end()) track_box = box->second;

    if (const auto predicted = predictor_->predict(prior, state, track_box)) {
      object.box = *predicted;
      object.from_3d = true;
      object.prediction_horizon = (prior.timestamp - state.timestamp).seconds();

      // depth: median camera z of the landmarks projected into the image
      const gtsam::Pose3 L_W_k = predictObjectPose(state, prior.timestamp);
      const gtsam::Pose3 X_C_L = prior.X_W_k.inverse() * L_W_k;
      std::vector<double> depths;
      for (const auto& [index, pixel] :
           projectLandmarks(*camera_, prior.X_W_k, L_W_k, state.m_L)) {
        depths.push_back((X_C_L * state.m_L[index]).z());
      }
      if (!depths.empty()) {
        std::nth_element(depths.begin(), depths.begin() + depths.size() / 2,
                         depths.end());
        object.depth = depths[depths.size() / 2];
      }
      return object;
    }
  }

  // else from the 2D box Kalman filter (already predicted to this image)
  object.box = kalmanBox(track.mean);
  object.from_3d = false;
  object.prediction_horizon =
      static_cast<double>(num_updates_ - track.last_match_update) *
      params_.frame_period;
  return object;
}

void FactorGraphObjectTracker::setOcclusion(
    std::vector<Association::Object>& objects) const {
  const cv::Size size = camera_->getParams().imageSize();
  for (size_t j = 0; j < objects.size(); j++) {
    Association::Object& object = objects[j];
    // mostly outside the image
    if (fractionInImage(object.box, size) < 0.5) {
      object.p_detect = params_.p_detect_out_of_view;
      continue;
    }
    // more than half covered by a nearer object
    if (!std::isfinite(object.depth)) continue;
    for (size_t i = 0; i < objects.size(); i++) {
      if (i == j || !std::isfinite(objects[i].depth) ||
          objects[i].depth >= object.depth) {
        continue;
      }
      if ((objects[i].box & object.box).area() > 0.5f * object.box.area()) {
        object.p_detect = params_.p_detect_occluded;
        break;
      }
    }
  }
}

std::vector<TrackedObjectDetection> FactorGraphObjectTracker::track(
    const std::vector<ObjectDetection>& detections,
    const ObjectTrackingPrior& prior, const cv::Mat& depth) {
  num_updates_++;
  DebugFrame debug;
  debug.frame_id = prior.frame_id;
  debug.timestamp = prior.timestamp;
  debug.detections = detections;

  // 1. predict every track
  for (Track& track : tracks_) {
    kalman_filter_.predict(track.mean, track.covariance);
  }
  for (Track& track : tracks_) {
    debug.objects.push_back(predictTrack(track, prior));
    debug.object_ids.push_back(track.id);
  }
  setOcclusion(debug.objects);

  // 2. measure each detection (box, confidence, depth in its mask)
  for (const ObjectDetection& detection : detections) {
    Association::Detection measurement;
    measurement.box = cv::Rect2f(detection.bounding_box);
    measurement.confidence = detection.confidence;
    measurement.depth = maskDepth(depth, detection.mask, detection.bounding_box,
                                  params_.min_depth_pixels);
    debug.measurements.push_back(measurement);
  }

  // 3. associate (with any extra term of a derived tracker)
  const std::vector<std::vector<double>> extra =
      extraLogLikelihood(detections, debug.object_ids, debug.objects, prior);
  debug.result =
      association_.associate(debug.objects, debug.measurements, extra);
  const Association::Result& result = debug.result;

  // 4. update tracks: matched Kalman filters and box histories, existence
  debug.detection_track.assign(detections.size(), ObjectId(-1));
  debug.detection_outcome.assign(detections.size(), "clutter");
  std::vector<TrackedObjectDetection> tracked;
  for (size_t j = 0; j < tracks_.size(); j++) {
    tracks_[j].p_exist = result.p_present.empty() ? debug.objects[j].p_exist
                                                  : result.p_present[j];
  }
  for (size_t d = 0; d < detections.size(); d++) {
    const int a = result.association[d];
    if (a < 0) continue;
    Track& track = tracks_[a];
    const cv::Rect2f box(detections[d].bounding_box);
    kalman_filter_.update(track.mean, track.covariance, toXyah(box));
    track.box_history[prior.timestamp] = box;
    track.last_match_update = num_updates_;
    // confirm on a match after the birth image
    if (!track.confirmed && track.born_update < num_updates_ &&
        track.p_exist > params_.confirm_threshold) {
      track.confirmed = true;
    }
    debug.detection_track[d] = track.id;
    debug.detection_outcome[d] = track.confirmed ? "matched" : "unconfirmed";

    if (track.confirmed) {
      TrackedObjectDetection output;
      static_cast<ObjectDetection&>(output) = detections[d];
      output.object_id = track.id;
      output.well_tracked = true;
      output.source = TrackedObjectDetection::DETECTION;
      tracked.push_back(output);
    }
  }

  // 5a. delete tracks that no longer exist; trim box histories
  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                               [&](const Track& track) {
                                 return track.p_exist <
                                        params_.delete_threshold;
                               }),
                tracks_.end());
  for (Track& track : tracks_) {
    while (track.box_history.size() > 60) {
      track.box_history.erase(track.box_history.begin());
    }
  }

  // 5b. births from NEW detections
  for (size_t d = 0; d < detections.size(); d++) {
    if (result.association[d] != Association::kNew) continue;
    if (detections[d].confidence < params_.birth_min_confidence) {
      debug.detection_outcome[d] = "new_low_confidence";
      continue;
    }
    Track track;
    track.id = next_id_;
    next_id_ = next_id_ + 1;
    const cv::Rect2f box(detections[d].bounding_box);
    kalman_filter_.initiate(track.mean, track.covariance, toXyah(box));
    track.p_exist = result.p_association[d];
    track.born_update = num_updates_;
    track.last_match_update = num_updates_;
    track.box_history[prior.timestamp] = box;
    debug.detection_track[d] = track.id;
    debug.detection_outcome[d] = "new";
    tracks_.push_back(std::move(track));
  }

  debug.tracked = tracked;
  debug_frame_ = std::move(debug);
  return tracked;
}

cv::Mat FactorGraphObjectTracker::drawDebugImage(const cv::Mat& rgb) const {
  cv::Mat image = rgb.clone();
  const auto colour = [](ObjectId id) {
    return Color::uniqueId(static_cast<int>(id)).bgra();
  };
  const cv::Scalar white(255, 255, 255), grey(150, 150, 150);
  const DebugFrame& f = debug_frame_;

  // predicted boxes: track colour (grey if Kalman-only), existence, depth
  for (size_t j = 0; j < f.objects.size(); j++) {
    const Association::Object& object = f.objects[j];
    const cv::Scalar c = object.from_3d ? colour(f.object_ids[j]) : grey;
    cv::rectangle(image, object.box, c, 1);
    std::ostringstream label;
    label << "pred " << static_cast<int>(f.object_ids[j]) << " P " << std::fixed
          << std::setprecision(2)
          << (f.result.p_present.empty() ? object.p_exist
                                         : f.result.p_present[j]);
    if (std::isfinite(object.depth)) label << " " << object.depth << "m";
    cv::putText(image, label.str(),
                cv::Point(static_cast<int>(object.box.x),
                          static_cast<int>(object.box.br().y) + 12),
                cv::FONT_HERSHEY_SIMPLEX, 0.35, c, 1);
  }

  // detections: thick in their track's colour, probability and outcome
  for (size_t d = 0; d < f.detections.size(); d++) {
    const ObjectId id = f.detection_track[d];
    const bool has_track = static_cast<int>(id) > 0;
    const cv::Scalar c = has_track ? colour(id) : white;
    cv::rectangle(image, f.detections[d].bounding_box, c, 2);
    std::ostringstream label;
    if (has_track) label << static_cast<int>(id) << " ";
    label << f.detection_outcome[d] << " p " << std::fixed
          << std::setprecision(2) << f.result.p_association[d];
    if (std::isfinite(f.measurements[d].depth)) {
      label << " " << f.measurements[d].depth << "m";
    }
    cv::putText(image, label.str(),
                cv::Point(f.detections[d].bounding_box.x,
                          std::max(10, f.detections[d].bounding_box.y - 4)),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, c, 1);
  }
  cv::putText(image,
              "factor graph frame " +
                  std::to_string(static_cast<size_t>(f.frame_id)) +
                  "  tracks " + std::to_string(tracks_.size()),
              cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, white, 1);
  return image;
}

void FactorGraphObjectTracker::writeDebugOutput(const cv::Mat& rgb) {
  if (debug_output_folder_.empty()) return;
  const std::filesystem::path folder(debug_output_folder_);
  const DebugFrame& f = debug_frame_;
  const size_t frame_id = static_cast<size_t>(f.frame_id);
  const int64_t stamp_ns = f.timestamp.nanoseconds();

  // image of this frame
  std::ostringstream name;
  name << "frame_" << std::setw(6) << std::setfill('0') << frame_id << ".png";
  cv::imwrite((folder / name.str()).string(), drawDebugImage(rgb));

  // one row per detection
  if (!association_csv_.is_open()) {
    association_csv_.open(folder / "association.csv");
    association_csv_ << "frame_id,timestamp_ns,detection_index,x,y,w,h,"
                        "confidence,depth,track_id,outcome,p_association\n";
  }
  for (size_t d = 0; d < f.detections.size(); d++) {
    const cv::Rect& b = f.detections[d].bounding_box;
    association_csv_ << frame_id << "," << stamp_ns << "," << d << "," << b.x
                     << "," << b.y << "," << b.width << "," << b.height << ","
                     << f.detections[d].confidence << ","
                     << f.measurements[d].depth << ","
                     << static_cast<int>(f.detection_track[d]) << ","
                     << f.detection_outcome[d] << ","
                     << f.result.p_association[d] << "\n";
  }

  // the output
  if (!tracked_csv_.is_open()) {
    tracked_csv_.open(folder / "tracked.csv");
    tracked_csv_ << "frame_id,timestamp_ns,track_id,x,y,w,h,confidence\n";
  }
  for (const TrackedObjectDetection& t : f.tracked) {
    const cv::Rect& b = t.bounding_box;
    tracked_csv_ << frame_id << "," << stamp_ns << ","
                 << static_cast<int>(t.object_id) << "," << b.x << "," << b.y
                 << "," << b.width << "," << b.height << "," << t.confidence
                 << "\n";
  }
}

}  // namespace dyno
