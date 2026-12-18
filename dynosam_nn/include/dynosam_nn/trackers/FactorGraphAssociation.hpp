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

#include <gtsam/base/Vector.h>

#include <limits>
#include <opencv4/opencv2/core.hpp>
#include <optional>
#include <vector>

#include "dynosam_common/utils/Macros.hpp"

namespace dyno {

/**
 * @brief Associates the detections of one image with predicted objects as a
 * discrete factor graph, conditioned on the predictions (not estimated).
 *
 *   A*, E* = argmax P(A, E | Z, X)
 *
 * Variables: a_d in {object 0..J-1, NEW, CLUTTER} per detection d, and
 * e_j in {ABSENT, PRESENT} per object j. Factors:
 * - phi_d(a_d): detection likelihood. For an object, Student-t per residual of
 *   the detection box to the predicted box clipped to the image (centre and
 *   size relative to the predicted size) and of the detection's depth to the
 *   predicted depth (relative); scales grow with the prediction horizon. NEW /
 *   CLUTTER: a constant (birth) weighted by the confidence c (c, 1 - c).
 *   Pairs below a log-likelihood gate are not considered.
 * - psi(a_d, a_d'): two detections never take the same object.
 * - existence, over (e_j, a_d gated to j): prior P(e_j); a match needs e_j
 *   PRESENT; a present object is detected with P_D, missed with 1 - P_D.
 * Solved exactly (max-product) with gtsam's DiscreteFactorGraph; marginals by
 * sum-product.
 *
 * Calibrated on USYD-4D mpt_5p_5 (see results/byte3d_tracker_README.md and the
 * association replay in dynosam2/test/test_concepts.cc).
 */
class FactorGraphAssociation {
 public:
  DYNO_POINTER_TYPEDEFS(FactorGraphAssociation)

  //! a_d values other than an object index
  static constexpr int kNew = -1;
  static constexpr int kClutter = -2;

  //! the predicted state of one object in the image
  struct Object {
    //! predicted box (not clipped)
    cv::Rect2f box;
    //! predicted depth [m]; NaN if unknown
    double depth{std::numeric_limits<double>::quiet_NaN()};
    //! time from the state the prediction starts from to this image [s]
    double prediction_horizon{1.0 / 15.0};
    //! prior probability that the object is present (in view, detectable)
    double p_exist{0.9};
    //! probability of detecting it if present (low when occluded)
    double p_detect{0.9};
    //! predicted from the 3D object state (else from a 2D box Kalman filter)
    bool from_3d{true};
  };

  struct Detection {
    cv::Rect2f box;
    //! median depth in the detection's mask [m]; NaN if unknown
    double depth{std::numeric_limits<double>::quiet_NaN()};
    double confidence{0.0};
  };

  //! residual scales of one kind of prediction
  struct LikelihoodParams {
    //! one-frame robust std of [du/w, dv/h, dw/w, dh/h, dz/z]
    gtsam::Vector5 sigma_one_frame;
    //! log-likelihood below which a pair is not considered
    double gate_loglik;
  };

  struct Params {
    //! predictions from the 3D object state (motion shift)
    LikelihoodParams from_3d{
        (gtsam::Vector5() << 0.0416, 0.0108, 0.077, 0.0331, 0.0281).finished(),
        -2.72};
    //! predictions from the 2D box Kalman filter (no depth)
    LikelihoodParams from_kalman{
        (gtsam::Vector5() << 0.2219, 0.0292, 0.4315, 0.0429, 0.0281).finished(),
        -5.94};
    //! detection depth minus predicted depth, relative (median)
    double depth_bias_rel{0.0135};
    double student_nu{4.0};
    //! log of the NEW / CLUTTER likelihood constant
    double birth_loglik{-1.42};
    //! depth term when a depth is missing (median over matches)
    double missing_depth_loglik{3.17};
    bool use_depth{true};
    //! image size, to clip predicted boxes; empty: no clipping
    cv::Size image_size{};
  };

  struct Result {
    //! per detection: object index, kNew or kClutter (MAP)
    std::vector<int> association;
    //! per detection: marginal probability of its MAP value
    std::vector<double> p_association;
    //! per detection: marginal over {objects..., NEW, CLUTTER}
    std::vector<gtsam::Vector> marginals;
    //! per object: present in the MAP
    std::vector<bool> present;
    //! per object: marginal P(e_j = PRESENT)
    std::vector<double> p_present;
  };

  //! with the default (calibrated) parameters
  FactorGraphAssociation();
  explicit FactorGraphAssociation(const Params& params);

  /**
   * @brief Associates detections with objects (MAP and marginals).
   *
   * @param objects predicted objects
   * @param detections detections of the image
   * @param extra_loglik optional [detection][object] log-likelihood added to
   * that of every gated pair (e.g. a dynamics term); empty: none
   * @return Result
   */
  Result associate(
      const std::vector<Object>& objects,
      const std::vector<Detection>& detections,
      const std::vector<std::vector<double>>& extra_loglik = {}) const;

  /**
   * @brief Log-likelihood of a detection given an object's prediction, or
   * nothing if the predicted box is outside the image.
   */
  std::optional<double> logLikelihood(const Detection& detection,
                                      const Object& object) const;

  /**
   * @brief Growth of the box residual scale with the prediction horizon h [s]:
   * 1 for one frame, then (0.011 + 0.289 sqrt(h)) / 0.0416 (fitted); the
   * depth scale grows with its square root.
   */
  static double horizonGrowth(double h);

  const Params& params() const { return params_; }

 private:
  Params params_;
};

}  // namespace dyno
