#include "dynosam_nn/ObjectDetectionTracker.hpp"

#include <glog/logging.h>

#include "dynosam_common/utils/TimingStats.hpp"

namespace dyno {

cv::Mat ObjectDetectionTrackerBase::colouredMask() const {
  const ObjectDetectionResult result = this->result();
  return result.colouredMask();
}

cv::Mat ObjectDetectionTrackerBase::mask() const {
  const ObjectDetectionResult result = this->result();
  return result.labelled_mask;
}

cv::Mat ObjectDetectionTrackerBase::inputImage() const {
  const ObjectDetectionResult result = this->result();
  return result.input_image;
}

ObjectDetectionTracker::ObjectDetectionTracker(
    ObjectDetectionEngine::Ptr detector, ObjectTracker::Ptr tracker)
    : detector_(CHECK_NOTNULL(detector)), tracker_(CHECK_NOTNULL(tracker)) {}

void ObjectDetectionTracker::warmUp(const cv::Size& image_size) {
  detector_->warmUp(image_size);
}

ObjectDetectionResult ObjectDetectionTracker::process(const cv::Mat& rgb) {
  return process(rgb, ObjectTrackingPrior{});
}

ObjectDetectionResult ObjectDetectionTracker::process(
    const cv::Mat& rgb, const ObjectTrackingPrior& prior) {
  return process(rgb, cv::Mat(), prior);
}

ObjectDetectionResult ObjectDetectionTracker::process(
    const cv::Mat& rgb, const cv::Mat& depth,
    const ObjectTrackingPrior& prior) {
  // Untracked detections of this image
  const std::vector<ObjectDetection> detections = detector_->detect(rgb);

  // Associate with existing tracks. Called even when there are no detections
  // so that tracks are predicted and aged every frame.
  std::vector<TrackedObjectDetection> tracked_detections;
  {
    utils::ChronoTimingStats timing("object_detection_tracker.track", 5);
    tracked_detections = tracker_->track(detections, prior, depth, rgb);
  }
  tracker_->writeDebugOutput(rgb);

  ObjectDetectionResult result;
  result.input_image = rgb;
  result.labelled_mask =
      cv::Mat::zeros(rgb.size(), ObjectDetectionTrackerBase::MaskDType);

  // Paint each valid (well tracked) object into the labelled mask with its
  // object id
  for (const TrackedObjectDetection& tracked_detection : tracked_detections) {
    if (!tracked_detection.isValid()) {
      continue;
    }

    cv::Mat single_label_mask =
        cv::Mat::zeros(rgb.size(), ObjectDetectionTrackerBase::MaskDType);
    single_label_mask.setTo(static_cast<int>(tracked_detection.object_id),
                            tracked_detection.mask);
    result.labelled_mask += single_label_mask;
  }

  // All tracked detections are returned, including ones that are not (yet)
  // well tracked
  result.detections = tracked_detections;

  result_ = result;
  return result_;
}

}  // namespace dyno
