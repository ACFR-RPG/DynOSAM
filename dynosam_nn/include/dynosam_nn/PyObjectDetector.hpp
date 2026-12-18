#pragma once

#include <any>
#include <map>
#include <opencv4/opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "dynosam_common/utils/Macros.hpp"
#include "dynosam_nn/ObjectDetectionTracker.hpp"
#include "dynosam_nn/bindings/PyBoostWrapper.hpp"

namespace dyno {

/**
 * @brief A C++ wrapper for an ObjectDetectionTrackerBase written in python!
 *
 * This class sets up the Python environment and wraps the Engine class. The
 * python engine does detection and tracking together (e.g. ultralytics
 * model.track()).
 */
class PyObjectDetectorWrapper : public ObjectDetectionTrackerBase {
 public:
  DYNO_POINTER_TYPEDEFS(PyObjectDetectorWrapper)
  using Kwargs = std::map<std::string, std::any>;

  PyObjectDetectorWrapper(const std::string& package,
                          const std::string& engine_class,
                          const Kwargs& args = Kwargs());

  ~PyObjectDetectorWrapper();

  static ObjectDetectionTrackerBase::Ptr CreateYoloDetector();
  static ObjectDetectionTrackerBase::Ptr CreateRTDETRDetector();

  // keep the base's process(rgb, prior) visible (it ignores the prior)
  using ObjectDetectionTrackerBase::process;
  ObjectDetectionResult process(const cv::Mat& image) override;
  ObjectDetectionResult result() const override;

 private:
  //! The wrapped ObjectDetectionTrackerBase Python Engine instance.
  bp::object engine_;
};

}  // namespace dyno
