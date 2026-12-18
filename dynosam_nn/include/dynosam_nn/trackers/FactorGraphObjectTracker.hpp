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
#include <vector>

#include "dynosam_nn/trackers/FactorGraphAssociation.hpp"
#include "dynosam_nn/trackers/ObjectBoxPredictor.hpp"
#include "dynosam_nn/trackers/ObjectTracker.hpp"
#include "dynosam_nn/trackers/byte_tracker/KalmanFilter.hpp"

namespace dyno {

/**
 * @brief Object tracker associating each image's detections with the tracks
 * by a discrete factor graph (FactorGraphAssociation), with a recursive
 * existence probability per track.
 *
 * Per image k:
 * 1. Predict every track: from its estimated object state when the prior has
 *    it (box by the box predictor, depth = median camera z of the projected
 *    landmarks), else from the track's 2D box Kalman filter (no depth).
 *    Existence prior pi_j = p_survive * P_j; detection probability P_D lower
 *    when a nearer track's box covers most of it or it is mostly outside the
 *    image.
 * 2. Measure each detection's depth: median of the depth image in its mask.
 * 3. Associate (MAP of the factor graph).
 * 4. Update: matched tracks' Kalman filters and box histories; every track's
 *    P_j = P(e_j = PRESENT | Z_k) from the graph.
 * 5. Lifecycle: a track is confirmed (output) once P_j > confirm_threshold
 *    after a match in a later image than its birth; deleted once
 *    P_j < delete_threshold. NEW detections with confidence >=
 *    birth_min_confidence start tracks with P_j = P(a_d = NEW).
 *
 * Output: the detections matched to confirmed tracks (detection box and
 * mask, id = track id).
 */
class FactorGraphObjectTracker : public ObjectTracker {
 public:
  DYNO_POINTER_TYPEDEFS(FactorGraphObjectTracker)

  struct Params {
    FactorGraphAssociation::Params association{};
    //! per-image survival probability of a track
    double p_survive{0.98};
    //! detection probability of a visible track (measured on mpt_5p_5)
    double p_detect{0.8};
    //! ... when a nearer track's box covers more than half of it
    double p_detect_occluded{0.3};
    //! ... when less than half of its predicted box is in the image
    double p_detect_out_of_view{0.05};
    double confirm_threshold{0.8};
    double delete_threshold{0.05};
    //! NEW detections below this confidence do not start tracks
    double birth_min_confidence{0.6};
    //! image period used for the Kalman prediction horizon [s]
    double frame_period{1.0 / 15.0};
    //! fewest valid depth pixels in a mask to measure its depth
    size_t min_depth_pixels{20};
  };

  //! one track's state
  struct Track {
    ObjectId id;
    byte_track::KalmanFilter::StateMean mean;
    byte_track::KalmanFilter::StateCov covariance;
    //! existence probability P_j
    double p_exist{0.0};
    bool confirmed{false};
    //! number of track calls when it was born / last matched
    size_t born_update{0};
    size_t last_match_update{0};
    //! matched detection boxes by image time (for the motion-shift predictor)
    std::map<Timestamp, cv::Rect2f> box_history;
  };

  //! What happened in the last call to track, for debugging
  struct DebugFrame {
    FrameId frame_id{0};
    Timestamp timestamp{};
    std::vector<ObjectDetection> detections;
    std::vector<FactorGraphAssociation::Detection> measurements;
    //! track id of each graph object
    std::vector<ObjectId> object_ids;
    std::vector<FactorGraphAssociation::Object> objects;
    FactorGraphAssociation::Result result;
    //! per detection: track id it was given (-1: none), and how
    std::vector<ObjectId> detection_track;
    std::vector<std::string> detection_outcome;
    std::vector<TrackedObjectDetection> tracked;
  };

  /**
   * @param camera camera model of the tracked images
   * @param predictor predicts each object's box from its estimated state
   * @param params tracker parameters
   * @param debug_output_folder where writeDebugOutput writes an image per frame
   * and the csv files; empty: no debug output
   */
  FactorGraphObjectTracker(Camera::Ptr camera,
                           ObjectBoxPredictor::Ptr predictor,
                           const Params& params,
                           const std::string& debug_output_folder = "");
  //! with the default parameters and no debug output
  FactorGraphObjectTracker(Camera::Ptr camera,
                           ObjectBoxPredictor::Ptr predictor);

  using ObjectTracker::track;

  /**
   * @brief Tracks with no prior and no depth.
   */
  std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections) override;

  /**
   * @brief Tracks with a prior and no depth.
   */
  std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections,
      const ObjectTrackingPrior& prior) override;

  /**
   * @brief Tracks with a prior and a depth image registered to the detections.
   *
   * @param detections untracked detections of image k
   * @param prior estimated object states and predicted camera pose for image k
   * @param depth depth [m] per pixel (CV_64F); empty when not available
   * @return std::vector<TrackedObjectDetection>
   */
  std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections,
      const ObjectTrackingPrior& prior, const cv::Mat& depth) override;

  /**
   * @brief Tracks with a prior and depth; the image is ignored here (derived
   * trackers may use it).
   */
  std::vector<TrackedObjectDetection> track(
      const std::vector<ObjectDetection>& detections,
      const ObjectTrackingPrior& prior, const cv::Mat& depth,
      const cv::Mat& rgb) override;

  /**
   * @brief Writes the debug image of the last frame, its rows of
   * association.csv and tracked.csv (the output) to the debug output folder
   * (if set).
   */
  void writeDebugOutput(const cv::Mat& rgb) override;

  /**
   * @brief The last frame drawn on its image: predicted boxes (thin, track
   * colour, dashed-grey when Kalman-only, with existence and depth),
   * detections (thick, colour of their track; white if none) with the
   * association probability and the outcome.
   */
  cv::Mat drawDebugImage(const cv::Mat& rgb) const;

  const DebugFrame& lastDebugFrame() const { return debug_frame_; }
  const std::vector<Track>& tracks() const { return tracks_; }

  /**
   * @brief Median of the valid (finite, > 0) depths inside the mask, or NaN if
   * there are fewer than min_pixels.
   */
  static double maskDepth(const cv::Mat& depth, const cv::Mat& mask,
                          const cv::Rect& box, size_t min_pixels);

 protected:
  /**
   * @brief Extra log-likelihood of every (detection, track) pair, added to the
   * association likelihood of gated pairs. Called in track() after the
   * predictions and detection measurements are made.
   *
   * Default: none (empty).
   *
   * @param detections detections of image k
   * @param track_ids track id of each predicted object (association object j)
   * @param objects predicted objects
   * @param prior estimated object states for image k
   * @return [detection][object] log-likelihood, or empty
   */
  virtual std::vector<std::vector<double>> extraLogLikelihood(
      const std::vector<ObjectDetection>& detections,
      const std::vector<ObjectId>& track_ids,
      const std::vector<FactorGraphAssociation::Object>& objects,
      const ObjectTrackingPrior& prior) {
    (void)detections;
    (void)track_ids;
    (void)objects;
    (void)prior;
    return {};
  }

  Camera::Ptr camera_;
  ObjectBoxPredictor::Ptr predictor_;

 private:
  //! the prediction of one track in this image
  FactorGraphAssociation::Object predictTrack(
      Track& track, const ObjectTrackingPrior& prior) const;

  //! lower detection probability of tracks covered by nearer ones
  void setOcclusion(std::vector<FactorGraphAssociation::Object>& objects) const;

  Params params_;
  FactorGraphAssociation association_;
  byte_track::KalmanFilter kalman_filter_;
  std::string debug_output_folder_;

  std::vector<Track> tracks_;
  ObjectId next_id_{1};
  //! number of track calls so far
  size_t num_updates_{0};
  DebugFrame debug_frame_;
  std::ofstream association_csv_;
  std::ofstream tracked_csv_;
};

}  // namespace dyno
