#pragma once

#include <opencv4/opencv2/opencv.hpp>
#include <vector>

#include "dynosam_common/utils/Macros.hpp"
#include "dynosam_core/DynamicObjects.hpp"

namespace dyno {

/**
 * @brief Base class for an object detection network (detection only, no
 * tracking).
 *
 * Produces the untracked detections of a single image. Assigning temporally
 * consistent object ids is the job of an ObjectTracker; the two are combined by
 * ObjectDetectionTracker (see ObjectDetectionTracker.hpp).
 *
 */
class ObjectDetectionEngine {
 public:
  DYNO_POINTER_TYPEDEFS(ObjectDetectionEngine)

  ObjectDetectionEngine() {}
  virtual ~ObjectDetectionEngine() {}

  /**
   * @brief Detect objects in a single RGB image.
   *
   * Each returned detection holds a binary mask (CV_8U, the size of the input
   * image), a bounding box in input image pixel coordinates, a class name and a
   * confidence. Detections carry no object id.
   *
   * @param rgb const cv::Mat& input image (3 channel)
   * @return std::vector<ObjectDetection>
   */
  virtual std::vector<ObjectDetection> detect(const cv::Mat& rgb) = 0;

  /**
   * @brief Warm up the network before the first real image, so one-off costs
   * (e.g. GPU buffer allocation, lazy CUDA kernel loading, TensorRT's first
   * inference) are paid at start-up instead of on the first frame.
   *
   * Must not change any state that affects later detections.
   *
   * @param image_size const cv::Size& size of the images detect() will get
   */
  virtual void warmUp(const cv::Size& image_size) = 0;
};

}  // namespace dyno
