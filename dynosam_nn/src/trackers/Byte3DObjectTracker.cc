#include "dynosam_nn/trackers/Byte3DObjectTracker.hpp"

#include <glog/logging.h>

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <opencv4/opencv2/imgcodecs.hpp>
#include <opencv4/opencv2/imgproc.hpp>
#include <sstream>
#include <unordered_set>

#include "dynosam_common/viz/Colour.hpp"

namespace dyno {

namespace {

using AssociationRecord = byte_track::ByteTracker::AssociationRecord;
using Outcome = AssociationRecord::Outcome;

byte_track::Rect<float> toByteTrackRect(const cv::Rect2f& rect) {
  return byte_track::Rect<float>(rect.x, rect.y, rect.width, rect.height);
}

cv::Rect2f toCvRect(const byte_track::Rect<float>& rect) {
  return cv::Rect2f(rect.x(), rect.y(), rect.width(), rect.height());
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float intersection = (a & b).area();
  const float union_area = a.area() + b.area() - intersection;
  return union_area > 0.0f ? intersection / union_area : 0.0f;
}

const char* outcomeName(Outcome outcome) {
  switch (outcome) {
    case Outcome::kMatchedHigh:
      return "matched_high";
    case Outcome::kMatchedLow:
      return "matched_low";
    case Outcome::kMatchedUnconfirmed:
      return "matched_unconfirmed";
    case Outcome::kUnmatched:
      return "unmatched";
    case Outcome::kNew:
      return "new";
  }
  return "unknown";
}

// "x,y,w,h" or ",,," when missing
std::string rectCsv(const std::optional<cv::Rect2f>& rect) {
  if (!rect) return ",,,";
  std::ostringstream ss;
  ss << rect->x << "," << rect->y << "," << rect->width << "," << rect->height;
  return ss.str();
}

std::string iouCsv(const std::optional<cv::Rect2f>& a,
                   const std::optional<cv::Rect2f>& b) {
  if (!a || !b) return "";
  std::ostringstream ss;
  ss << iou(*a, *b);
  return ss.str();
}

}  // namespace

Byte3DObjectTracker::Byte3DObjectTracker(Camera::Ptr camera,
                                         ObjectBoxPredictor::Ptr predictor,
                                         const std::string& debug_output_folder,
                                         std::optional<size_t> max_frames_lost)
    // ByteTrack's default keeps lost tracks 15 frames
    : ByteObjectTracker(max_frames_lost.value_or(15)),
      max_frames_lost_(max_frames_lost.value_or(15)),
      camera_(CHECK_NOTNULL(camera)),
      predictor_(CHECK_NOTNULL(predictor)),
      debug_output_folder_(debug_output_folder) {
  if (!debug_output_folder_.empty()) {
    std::filesystem::create_directories(debug_output_folder_);
  }
}

std::vector<TrackedObjectDetection> Byte3DObjectTracker::track(
    const std::vector<ObjectDetection>& detections) {
  return track(detections, ObjectTrackingPrior{});
}

std::vector<TrackedObjectDetection> Byte3DObjectTracker::track(
    const std::vector<ObjectDetection>& detections,
    const ObjectTrackingPrior& prior) {
  DebugFrame debug_frame;
  debug_frame.frame_id = prior.frame_id;
  debug_frame.timestamp = prior.timestamp;
  debug_frame.detections = detections;

  // predicted box of every prior object (object id = track id)
  std::unordered_map<size_t, byte_track::Rect<float>> predicted_rects;
  for (const auto& [object_id, object] : prior.objects) {
    // the track's box in the image of the object's last estimate, if known
    std::optional<cv::Rect2f> track_box;
    const auto history = box_histories_.find(object_id);
    if (history != box_histories_.end()) {
      const auto box = history->second.boxes.find(object.timestamp);
      if (box != history->second.boxes.end()) {
        track_box = box->second;
      }
    }

    ObjectPrediction prediction;
    prediction.box = predictor_->predict(prior, object, track_box);
    if (prediction.box) {
      predicted_rects.emplace(static_cast<size_t>(object_id),
                              toByteTrackRect(*prediction.box));
    }

    // projected landmarks and their depth, for the debug output only
    if (!debug_output_folder_.empty()) {
      const gtsam::Pose3 L_W_k = predictObjectPose(object, prior.timestamp);
      prediction.landmarks =
          projectLandmarks(*camera_, prior.X_W_k, L_W_k, object.m_L);
      prediction.prediction_horizon =
          (prior.timestamp - object.timestamp).seconds();
      std::vector<double> depths;
      const gtsam::Pose3 X_C_L = prior.X_W_k.inverse() * L_W_k;
      for (const auto& [index, pixel] : prediction.landmarks) {
        depths.push_back((X_C_L * object.m_L[index]).z());
      }
      if (!depths.empty()) {
        std::nth_element(depths.begin(), depths.begin() + depths.size() / 2,
                         depths.end());
        prediction.depth = depths[depths.size() / 2];
      }
    }
    debug_frame.predictions.emplace(object_id, prediction);
  }

  // associate with the predicted boxes
  const std::vector<TrackedObjectDetection> tracked =
      toTrackedDetections(impl_tracker_.update(detections, predicted_rects));

  // remember each track's box in this image, with its time: the matched
  // detection's box, not the Kalman-filtered output box, which lags the object
  // after a large motion (its velocity state does not know the 3D motion)
  debug_frame.association = impl_tracker_.lastAssociation();
  num_updates_++;
  for (const AssociationRecord& record : debug_frame.association) {
    if (!record.detection_rect) continue;
    BoxHistory& history =
        box_histories_[static_cast<ObjectId>(record.track_id)];
    history.boxes[prior.timestamp] = toCvRect(*record.detection_rect);
    history.last_update = num_updates_;
    // keep the most recent max_frames_lost + 1 boxes
    while (history.boxes.size() > max_frames_lost_ + 1) {
      history.boxes.erase(history.boxes.begin());
    }
  }
  // forget tracks not matched for longer than a lost track is kept
  for (auto it = box_histories_.begin(); it != box_histories_.end();) {
    if (num_updates_ - it->second.last_update > max_frames_lost_) {
      it = box_histories_.erase(it);
    } else {
      ++it;
    }
  }
  debug_frame.tracked = tracked;
  debug_frame_ = std::move(debug_frame);
  return tracked;
}

void Byte3DObjectTracker::writeDebugOutput(const cv::Mat& rgb) {
  if (debug_output_folder_.empty()) {
    return;
  }
  const std::filesystem::path folder(debug_output_folder_);

  // image of this frame
  std::ostringstream name;
  name << "frame_" << std::setw(6) << std::setfill('0')
       << static_cast<size_t>(debug_frame_.frame_id) << ".png";
  cv::imwrite((folder / name.str()).string(), drawDebugImage(rgb));

  // one csv row per track (or new track) of this frame
  if (!debug_csv_.is_open()) {
    debug_csv_.open(folder / "tracker_debug.csv");
    debug_csv_ << "frame_id,timestamp,track_id,outcome,"
                  "kalman_x,kalman_y,kalman_w,kalman_h,"
                  "predicted_x,predicted_y,predicted_w,predicted_h,"
                  "detection_x,detection_y,detection_w,detection_h,"
                  "iou_kalman_detection,iou_predicted_detection,"
                  "num_landmarks_in_view\n";
  }
  for (const AssociationRecord& record : debug_frame_.association) {
    const std::optional<cv::Rect2f> kalman = toCvRect(record.kalman_rect);
    std::optional<cv::Rect2f> predicted, detection;
    if (record.predicted_rect) predicted = toCvRect(*record.predicted_rect);
    if (record.detection_rect) detection = toCvRect(*record.detection_rect);

    size_t num_landmarks = 0;
    const auto prediction =
        debug_frame_.predictions.find(static_cast<ObjectId>(record.track_id));
    if (prediction != debug_frame_.predictions.end()) {
      num_landmarks = prediction->second.landmarks.size();
    }

    debug_csv_ << static_cast<size_t>(debug_frame_.frame_id) << ","
               << debug_frame_.timestamp.seconds() << "," << record.track_id
               << "," << outcomeName(record.outcome) << "," << rectCsv(kalman)
               << "," << rectCsv(predicted) << "," << rectCsv(detection) << ","
               << iouCsv(kalman, detection) << ","
               << iouCsv(predicted, detection) << "," << num_landmarks << "\n";
  }
  debug_csv_.flush();

  // offline association inputs: prior objects, detections, detection masks
  const int64_t stamp_ns = debug_frame_.timestamp.nanoseconds();
  const size_t frame = static_cast<size_t>(debug_frame_.frame_id);
  if (!objects_csv_.is_open()) {
    objects_csv_.open(folder / "objects.csv");
    objects_csv_
        << "frame_id,timestamp_ns,object_id,has_track,"
           "predicted_x,predicted_y,predicted_w,predicted_h,"
           "kalman_x,kalman_y,kalman_w,kalman_h,"
           "predicted_depth,prediction_horizon,num_landmarks_in_view\n";
    detections_csv_.open(folder / "detections.csv");
    detections_csv_ << "frame_id,timestamp_ns,detection_index,x,y,w,h,"
                       "confidence,class_name\n";
    std::filesystem::create_directories(folder / "masks");
  }
  std::unordered_map<size_t, const AssociationRecord*> records;
  for (const AssociationRecord& record : debug_frame_.association) {
    records[record.track_id] = &record;
  }
  for (const auto& [object_id, prediction] : debug_frame_.predictions) {
    const auto record = records.find(static_cast<size_t>(object_id));
    const bool has_track =
        record != records.end() && record->second->outcome != Outcome::kNew;
    std::optional<cv::Rect2f> kalman;
    if (has_track) kalman = toCvRect(record->second->kalman_rect);
    objects_csv_ << frame << "," << stamp_ns << ","
                 << static_cast<int>(object_id) << "," << has_track << ","
                 << rectCsv(prediction.box) << "," << rectCsv(kalman) << ",";
    if (prediction.depth) objects_csv_ << *prediction.depth;
    objects_csv_ << "," << prediction.prediction_horizon << ","
                 << prediction.landmarks.size() << "\n";
  }
  objects_csv_.flush();

  cv::Mat labels = cv::Mat::zeros(rgb.size(), CV_16UC1);
  for (size_t d = 0; d < debug_frame_.detections.size(); d++) {
    const ObjectDetection& detection = debug_frame_.detections[d];
    const cv::Rect& b = detection.bounding_box;
    detections_csv_ << frame << "," << stamp_ns << "," << d << "," << b.x << ","
                    << b.y << "," << b.width << "," << b.height << ","
                    << detection.confidence << "," << detection.class_name
                    << "\n";
    if (!detection.mask.empty() && detection.mask.size() == labels.size()) {
      labels.setTo(static_cast<uint16_t>(d + 1), detection.mask);
    }
  }
  detections_csv_.flush();

  // the output, with each track's matched detection box (as the factor-graph
  // tracker's tracked.csv, for evaluation)
  if (!tracked_csv_.is_open()) {
    tracked_csv_.open(folder / "tracked.csv");
    tracked_csv_ << "frame_id,timestamp_ns,track_id,x,y,w,h,confidence\n";
  }
  for (const TrackedObjectDetection& t : debug_frame_.tracked) {
    if (!t.isValid()) continue;
    cv::Rect2f b = t.bounding_box;
    const auto record = records.find(static_cast<size_t>(t.object_id));
    if (record != records.end() && record->second->detection_rect) {
      b = toCvRect(*record->second->detection_rect);
    }
    tracked_csv_ << frame << "," << stamp_ns << ","
                 << static_cast<int>(t.object_id) << "," << b.x << "," << b.y
                 << "," << b.width << "," << b.height << "," << t.confidence
                 << "\n";
  }
  tracked_csv_.flush();
  std::ostringstream mask_name;
  mask_name << "frame_" << std::setw(6) << std::setfill('0') << frame << ".png";
  cv::imwrite((folder / "masks" / mask_name.str()).string(), labels);
}

cv::Mat Byte3DObjectTracker::drawDebugImage(const cv::Mat& rgb) const {
  cv::Mat image = rgb.clone();
  if (image.channels() == 1) {
    cv::cvtColor(image, image, cv::COLOR_GRAY2BGR);
  }
  const cv::Scalar white(255, 255, 255), grey(160, 160, 160);
  const auto colour = [](size_t track_id) {
    return Color::uniqueId(track_id).bgra();
  };

  // detections (white) with confidence
  for (const ObjectDetection& detection : debug_frame_.detections) {
    cv::rectangle(image, detection.bounding_box, white, 1);
    std::ostringstream label;
    label << std::fixed << std::setprecision(2) << detection.confidence;
    cv::putText(image, label.str(),
                detection.bounding_box.br() + cv::Point(-30, -4),
                cv::FONT_HERSHEY_SIMPLEX, 0.35, white, 1);
  }

  // per existing track: Kalman box (grey) and predicted box (object colour)
  for (const AssociationRecord& record : debug_frame_.association) {
    if (record.outcome == Outcome::kNew) continue;
    cv::rectangle(image, toCvRect(record.kalman_rect), grey, 1);
    if (record.predicted_rect) {
      cv::rectangle(image, toCvRect(*record.predicted_rect),
                    colour(record.track_id), 1);
    }
  }

  // projected landmarks of each prior object; small and grey when the tracker
  // has no track (tracked, lost or unconfirmed) for it, e.g. already removed
  std::unordered_set<size_t> track_ids;
  for (const AssociationRecord& record : debug_frame_.association) {
    track_ids.insert(record.track_id);
  }
  for (const auto& [object_id, prediction] : debug_frame_.predictions) {
    const size_t id = static_cast<size_t>(object_id);
    const bool has_track = track_ids.count(id) > 0;
    for (const auto& [index, pixel] : prediction.landmarks) {
      cv::circle(image, cv::Point2f(pixel.x(), pixel.y()), has_track ? 2 : 1,
                 has_track ? colour(id) : grey, cv::FILLED);
    }
  }

  // tracked boxes (thick) with id and how they were matched
  std::unordered_map<size_t, Outcome> outcomes;
  std::unordered_map<size_t, bool> used_prediction;
  for (const AssociationRecord& record : debug_frame_.association) {
    outcomes[record.track_id] = record.outcome;
    used_prediction[record.track_id] = record.predicted_rect.has_value();
  }
  for (const TrackedObjectDetection& tracked : debug_frame_.tracked) {
    const size_t id = static_cast<size_t>(tracked.object_id);
    cv::rectangle(image, tracked.bounding_box, colour(id), 2);

    std::string how = "?";
    const auto outcome = outcomes.find(id);
    if (outcome != outcomes.end()) {
      if (outcome->second == Outcome::kNew) {
        how = "new";
      } else if (outcome->second == Outcome::kUnmatched) {
        how = "unmatched";
      } else {
        how = used_prediction[id] ? "3D" : "kalman";
      }
    }
    cv::putText(image, std::to_string(id) + " " + how,
                tracked.bounding_box.tl() + cv::Point(0, -4),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, colour(id), 1);
  }

  // frame header
  cv::putText(
      image,
      "frame " + std::to_string(static_cast<size_t>(debug_frame_.frame_id)) +
          "  dets " + std::to_string(debug_frame_.detections.size()) +
          "  prior objects " + std::to_string(debug_frame_.predictions.size()),
      cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, white, 1);
  return image;
}

}  // namespace dyno
