#pragma once

#include <opencv4/opencv2/opencv.hpp>

#include "dynosam_common/utils/Macros.hpp"
#include "dynosam_core/DynamicObjects.hpp"
#include "dynosam_nn/ObjectDetector.hpp"
#include "dynosam_nn/trackers/ObjectTracker.hpp"
#include "dynosam_sensors/ImageTypes.hpp"

namespace dyno {

/**
 * @brief Base class for anything that turns an RGB image into tracked object
 * instances (an ObjectDetectionResult).
 *
 * This is the interface the frontends use. Implementations either compose a
 * separate detector and tracker (ObjectDetectionTracker) or do detection and
 * tracking together in one class (e.g. the ultralytics model.track() engine
 * wrapped by PyObjectDetectorWrapper).
 *
 * Contract of the result: object ids are > background_label and temporally
 * consistent across calls; the labelled mask has type MaskDType and the size of
 * the input image.
 *
 */
class ObjectDetectionTrackerBase {
 public:
  DYNO_POINTER_TYPEDEFS(ObjectDetectionTrackerBase)

  /// @brief Expected output mask (OpenCV) type
  constexpr static int MaskDType = ImageType::MotionMask::OpenCVType;

  ObjectDetectionTrackerBase() {}
  virtual ~ObjectDetectionTrackerBase() {}

  /**
   * @brief Detect and track objects in the next RGB image of the sequence.
   * Images must be given in temporal order.
   *
   * @param rgb const cv::Mat&
   * @return ObjectDetectionResult
   */
  virtual ObjectDetectionResult process(const cv::Mat& rgb) = 0;

  /**
   * @brief Detect and track objects in the next RGB image, given estimated
   * object states that the tracker may use to predict its tracks.
   *
   * Default: the prior is ignored (process(rgb)).
   *
   * @param rgb const cv::Mat&
   * @param prior estimated object states for this image
   * @return ObjectDetectionResult
   */
  virtual ObjectDetectionResult process(const cv::Mat& rgb,
                                        const ObjectTrackingPrior& prior) {
    (void)prior;
    return process(rgb);
  }

  /**
   * @brief Detect and track with a prior and a depth image registered to rgb,
   * which a tracker may use to measure each detection's depth.
   *
   * Default: the depth is ignored (process(rgb, prior)).
   *
   * @param rgb const cv::Mat&
   * @param depth depth [m] per pixel of rgb (CV_64F); empty when not available
   * @param prior estimated object states for this image
   * @return ObjectDetectionResult
   */
  virtual ObjectDetectionResult process(const cv::Mat& rgb,
                                        const cv::Mat& depth,
                                        const ObjectTrackingPrior& prior) {
    (void)depth;
    return process(rgb, prior);
  }

  /**
   * @brief The latest result produced by process().
   *
   * @return ObjectDetectionResult
   */
  virtual ObjectDetectionResult result() const = 0;

  /**
   * @brief Warm up before the first image (see ObjectDetectionEngine::warmUp).
   * Call once, at start-up. Must not create or change tracks.
   *
   * Default: nothing to warm up.
   *
   * @param image_size const cv::Size& size of the images process() will get
   */
  virtual void warmUp(const cv::Size& image_size) {}

  /**
   * @brief Get the generated labelled object mask.
   * All pixels == 0 are background and all pixels >0 represents a unique object
   * label $j$ which is the tracked obejct instance.
   *
   * Mask must be of type MaskDType.
   * Mask will be empty if result() is invalid
   *
   * @return cv::Mat
   */
  cv::Mat mask() const;

  /**
   * @brief Visualisation of mask where objects are uniquely coloured by their
   * object ids and overalyed on the background rgb image
   *
   * @return cv::Mat
   */
  cv::Mat colouredMask() const;

  /**
   * @brief The RGB input image that was used for inference
   *
   * @return cv::Mat
   */
  cv::Mat inputImage() const;
};

/**
 * @brief Detection and tracking as two separate stages: an
 * ObjectDetectionEngine produces untracked detections for each image, an
 * ObjectTracker associates them over time and assigns object ids, and the
 * labelled mask is built from the tracked detections.
 *
 * The tracker is called on every image, including images with no detections,
 * so that its tracks are predicted and aged every frame.
 *
 */
class ObjectDetectionTracker : public ObjectDetectionTrackerBase {
 public:
  DYNO_POINTER_TYPEDEFS(ObjectDetectionTracker)

  ObjectDetectionTracker(ObjectDetectionEngine::Ptr detector,
                         ObjectTracker::Ptr tracker);

  /**
   * @brief Detect and track with no prior (process(rgb,
   * ObjectTrackingPrior{})).
   */
  ObjectDetectionResult process(const cv::Mat& rgb) override;
  /**
   * @brief Detect, then track with the prior passed to the tracker
   * (ObjectTracker::track(detections, prior)).
   */
  ObjectDetectionResult process(const cv::Mat& rgb,
                                const ObjectTrackingPrior& prior) override;
  /**
   * @brief Detect, then track with the prior and depth passed to the tracker
   * (ObjectTracker::track(detections, prior, depth)).
   */
  ObjectDetectionResult process(const cv::Mat& rgb, const cv::Mat& depth,
                                const ObjectTrackingPrior& prior) override;
  ObjectDetectionResult result() const override { return result_; }

  /**
   * @brief Warms up the detector only (ObjectDetectionEngine::warmUp); the
   * tracker is not touched, so no tracks are created from warm-up images.
   * Derived classes can override this to warm up more.
   */
  void warmUp(const cv::Size& image_size) override;

 private:
  ObjectDetectionEngine::Ptr detector_;
  ObjectTracker::Ptr tracker_;

  //! Latest result set by calling process
  ObjectDetectionResult result_;
};

}  // namespace dyno
