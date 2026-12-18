/*
 *   Copyright (c) 2024 ACFR-RPG, University of Sydney, Jesse Morris
 (jesse.morris@sydney.edu.au)
 *   All rights reserved.

 *   Permission is hereby granted, free of charge, to any person obtaining a
 copy
 *   of this software and associated documentation files (the "Software"), to
 deal
 *   in the Software without restriction, including without limitation the
 rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:

 *   The above copyright notice and this permission notice shall be included in
 all
 *   copies or substantial portions of the Software.

 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 THE
 *   SOFTWARE.
 */

#pragma once

#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "dynosam_nn/trackers/ByteObjectTracker.hpp"
#include "dynosam_nn/trackers/ObjectBoxPredictor.hpp"

namespace dyno {

/**
 * @brief ByteTrack whose association uses boxes predicted from the estimated
 * object states (predict in 3D, associate in 2D).
 *
 * For every object in the prior that is a current track (object id = track
 * id), the box predictor gives its box in image k; ByteTrack associates with
 * it instead of the track's Kalman-predicted box (the Kalman filter is still
 * updated with the matched detection). Without a prior, or where the predictor
 * gives no box, it behaves as ByteObjectTracker.
 *
 * Prototype, not the intended final design: ByteTrack's 2D Kalman filter is
 * still kept and updated with every matched detection, but where a 3D box
 * exists its prediction is unused. It remains as the fallback prediction (no
 * prior, too few landmarks, tracks the estimator does not know), smooths the
 * output boxes and is used for duplicate removal. Its pixel velocity state
 * does not know the 3D motion, so it lags after large motions. The final
 * system should make the 3D estimate the tracker's motion model rather than an
 * override of the 2D filter.
 */
class Byte3DObjectTracker : public ByteObjectTracker {
 public:
  DYNO_POINTER_TYPEDEFS(Byte3DObjectTracker)

  //! One object's predicted state in image k, for debugging
  struct ObjectPrediction {
    //! box from the predictor, if any
    std::optional<cv::Rect2f> box;
    //! landmarks projected at the predicted object and camera pose
    std::map<size_t, Keypoint> landmarks;
    //! median depth (camera z) of those landmarks [m]
    std::optional<double> depth;
    //! time from the object's last estimate to this image [s]
    double prediction_horizon{0.0};
  };

  //! What happened in the last call to track, for debugging
  struct DebugFrame {
    FrameId frame_id{0};
    Timestamp timestamp{};
    std::vector<ObjectDetection> detections;
    std::unordered_map<ObjectId, ObjectPrediction> predictions;
    std::vector<byte_track::ByteTracker::AssociationRecord> association;
    std::vector<TrackedObjectDetection> tracked;
  };

  /**
   * @param camera camera model of the tracked images
   * @param predictor predicts each object's box from its estimated state
   * @param debug_output_folder where writeDebugOutput writes an image per frame
   * and tracker_debug.csv; empty: no debug output
   * @param max_frames_lost frames a lost track is kept before it is removed;
   * nothing: ByteTrack's default (15)
   */
  Byte3DObjectTracker(Camera::Ptr camera, ObjectBoxPredictor::Ptr predictor,
                      const std::string& debug_output_folder = "",
                      std::optional<size_t> max_frames_lost = std::nullopt);

  using ByteObjectTracker::track;

  /**
   * @brief Tracks with no prior (as ByteObjectTracker).
   */
  std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections) override;

  /**
   * @brief Tracks, associating with the boxes predicted from the prior.
   *
   * @param detections untracked detections of image k
   * @param prior estimated object states and predicted camera pose for image k
   * @return std::vector<TrackedObjectDetection>
   */
  std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections,
      const ObjectTrackingPrior& prior) override;

  /**
   * @brief Writes the debug image of the last frame and its rows of
   * tracker_debug.csv to the debug output folder (if set).
   *
   * Also writes the inputs of an offline association experiment:
   * objects.csv (per prior object: predicted box, median landmark depth,
   * prediction horizon, whether it has a track and its Kalman box),
   * detections.csv (every detection with its index) and masks/ (a 16-bit label
   * image per frame, pixel = detection index + 1, 0 = none; later detections
   * overwrite earlier ones where masks overlap). tracked.csv: the output
   * with each track's matched detection box (for evaluation).
   */
  void writeDebugOutput(const cv::Mat& rgb) override;

  /**
   * @brief The last frame drawn on its image: detections (white), Kalman boxes
   * (thin grey), predicted boxes (object colour, thin) and projected landmarks
   * (object colour; small grey for prior objects with no track in the tracker),
   * tracked boxes (object colour, thick) with id and how they were matched.
   *
   * @param rgb the image of the last frame (BGR, 8-bit)
   * @return cv::Mat annotated copy
   */
  cv::Mat drawDebugImage(const cv::Mat& rgb) const;

  const DebugFrame& lastDebugFrame() const { return debug_frame_; }

 private:
  //! a track's recent matched detection boxes, by image time
  struct BoxHistory {
    std::map<Timestamp, cv::Rect2f> boxes;
    //! index (count of track calls) of the last box added
    size_t last_update{0};
  };

  Camera::Ptr camera_;
  ObjectBoxPredictor::Ptr predictor_;
  std::string debug_output_folder_;

  //! frames a lost track is kept by ByteTrack; also how many matched boxes are
  //! kept per track, and how long a track's history outlives its last match
  size_t max_frames_lost_;
  //! number of track calls so far
  size_t num_updates_{0};
  //! recent matched detection boxes of every track, so the motion-shift
  //! predictor can use the box of the image of the object's last estimate
  //! (which can be older than the track's last match)
  std::unordered_map<ObjectId, BoxHistory> box_histories_;
  //! filled by every track call
  DebugFrame debug_frame_;
  //! opened on the first writeDebugOutput
  std::ofstream debug_csv_;
  //! inputs for offline association experiments (written with debug output)
  std::ofstream objects_csv_;
  std::ofstream detections_csv_;
  //! the output with matched detection boxes, for evaluation
  std::ofstream tracked_csv_;
};

}  // namespace dyno
