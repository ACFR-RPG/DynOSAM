#include "dynosam_nn/trackers/FactorGraphAssociation.hpp"

#include <glog/logging.h>
#include <gtsam/discrete/DiscreteFactorGraph.h>
#include <gtsam/discrete/DiscreteMarginals.h>
#include <gtsam/inference/Symbol.h>

#include <cmath>
#include <functional>

namespace dyno {

namespace {

using gtsam::DecisionTreeFactor;
using gtsam::DiscreteKey;
using gtsam::DiscreteKeys;
using gtsam::DiscreteValues;

DiscreteKey associationKey(size_t d, size_t num_objects) {
  return {gtsam::Symbol('a', d), num_objects + 2};
}
DiscreteKey existenceKey(size_t j) { return {gtsam::Symbol('e', j), 2}; }

// A factor from a function of the keys' values. gtsam's table order has the
// last key varying fastest; checked against the factor in debug builds.
DecisionTreeFactor makeFactor(
    const DiscreteKeys& keys,
    const std::function<double(const std::vector<size_t>&)>& f) {
  size_t n = 1;
  for (const DiscreteKey& key : keys) n *= key.second;

  const auto decode = [&](size_t i) {
    std::vector<size_t> values(keys.size());
    for (int m = static_cast<int>(keys.size()) - 1; m >= 0; m--) {
      values[m] = i % keys[m].second;
      i /= keys[m].second;
    }
    return values;
  };

  std::vector<double> table(n);
  for (size_t i = 0; i < n; i++) table[i] = f(decode(i));
  const DecisionTreeFactor factor(keys, table);

#ifndef NDEBUG
  for (size_t i = 0; i < n; i++) {
    const std::vector<size_t> values = decode(i);
    DiscreteValues assignment;
    for (size_t m = 0; m < keys.size(); m++) {
      assignment[keys[m].first] = values[m];
    }
    CHECK(std::abs(factor(assignment) - table[i]) < 1e-12)
        << "Unexpected DecisionTreeFactor table ordering";
  }
#endif
  return factor;
}

}  // namespace

FactorGraphAssociation::FactorGraphAssociation()
    : FactorGraphAssociation(Params{}) {}

FactorGraphAssociation::FactorGraphAssociation(const Params& params)
    : params_(params) {}

double FactorGraphAssociation::horizonGrowth(double h) {
  if (h <= 0.07) return 1.0;
  return std::max(1.0, (0.011 + 0.289 * std::sqrt(h)) / 0.0416);
}

std::optional<double> FactorGraphAssociation::logLikelihood(
    const Detection& detection, const Object& object) const {
  // predicted box clipped to the image, as the detector sees it
  cv::Rect2f b = object.box;
  if (!params_.image_size.empty()) {
    b &= cv::Rect2f(0.0f, 0.0f, static_cast<float>(params_.image_size.width),
                    static_cast<float>(params_.image_size.height));
  }
  if (b.width <= 1.0f || b.height <= 1.0f) {
    return std::nullopt;
  }

  // residuals relative to the predicted size
  const cv::Rect2f& z = detection.box;
  const double residuals[4] = {
      ((z.x + 0.5 * z.width) - (b.x + 0.5 * b.width)) / b.width,
      ((z.y + 0.5 * z.height) - (b.y + 0.5 * b.height)) / b.height,
      (z.width - b.width) / b.width, (z.height - b.height) / b.height};

  const LikelihoodParams& lp =
      object.from_3d ? params_.from_3d : params_.from_kalman;
  const double g = horizonGrowth(object.prediction_horizon);
  const auto studentT = [&](double r, double sigma) {
    const double t = r / sigma;
    return -std::log(sigma) - 0.5 * (params_.student_nu + 1.0) *
                                  std::log(1.0 + t * t / params_.student_nu);
  };

  // box terms
  double loglik = 0.0;
  for (int i = 0; i < 4; i++) {
    loglik += studentT(residuals[i], lp.sigma_one_frame(i) * g);
  }
  // depth term (neutral when a depth is missing)
  if (params_.use_depth) {
    if (std::isfinite(detection.depth) && std::isfinite(object.depth)) {
      const double r = (detection.depth - object.depth) / object.depth -
                       params_.depth_bias_rel;
      loglik += studentT(r, lp.sigma_one_frame(4) * std::sqrt(g));
    } else {
      loglik += params_.missing_depth_loglik;
    }
  }
  return loglik;
}

FactorGraphAssociation::Result FactorGraphAssociation::associate(
    const std::vector<Object>& objects,
    const std::vector<Detection>& detections,
    const std::vector<std::vector<double>>& extra_loglik) const {
  const size_t J = objects.size();
  const size_t D = detections.size();
  const size_t kNewValue = J, kClutterValue = J + 1;

  // gated pairs and their likelihoods
  std::vector<std::vector<bool>> gated(D, std::vector<bool>(J, false));
  std::vector<std::vector<double>> likelihood(D, std::vector<double>(J, 0.0));
  for (size_t d = 0; d < D; d++) {
    for (size_t j = 0; j < J; j++) {
      const std::optional<double> loglik =
          logLikelihood(detections[d], objects[j]);
      const LikelihoodParams& lp =
          objects[j].from_3d ? params_.from_3d : params_.from_kalman;
      // gated on the box (and depth) likelihood; the extra term is added
      if (loglik && *loglik >= lp.gate_loglik) {
        gated[d][j] = true;
        const double extra = extra_loglik.empty() ? 0.0 : extra_loglik[d][j];
        likelihood[d][j] = std::exp(*loglik + extra);
      }
    }
  }

  gtsam::DiscreteFactorGraph graph;

  // phi_d: detection likelihood
  const double birth = std::exp(params_.birth_loglik);
  for (size_t d = 0; d < D; d++) {
    const double c = detections[d].confidence;
    graph.push_back(
        makeFactor({associationKey(d, J)}, [&](const std::vector<size_t>& v) {
          const size_t a = v[0];
          if (a == kNewValue) return c * birth;
          if (a == kClutterValue) return (1.0 - c) * birth;
          return gated[d][a] ? c * likelihood[d][a] : 0.0;
        }));
  }

  // psi: two detections never take the same object
  for (size_t d = 0; d < D; d++) {
    for (size_t d2 = d + 1; d2 < D; d2++) {
      bool share_object = false;
      for (size_t j = 0; j < J; j++) {
        share_object |= gated[d][j] && gated[d2][j];
      }
      if (!share_object) continue;
      graph.push_back(makeFactor({associationKey(d, J), associationKey(d2, J)},
                                 [&](const std::vector<size_t>& v) {
                                   return (v[0] == v[1] && v[0] < J) ? 0.0
                                                                     : 1.0;
                                 }));
    }
  }

  // existence: prior, a match needs PRESENT, detected with P_D
  for (size_t j = 0; j < J; j++) {
    DiscreteKeys keys{existenceKey(j)};
    for (size_t d = 0; d < D; d++) {
      if (gated[d][j]) keys.push_back(associationKey(d, J));
    }
    const Object& object = objects[j];
    graph.push_back(makeFactor(keys, [&](const std::vector<size_t>& v) {
      const bool present = v[0] == 1;
      bool matched = false;
      for (size_t m = 1; m < v.size(); m++) matched |= v[m] == j;
      if (!present) return matched ? 0.0 : 1.0 - object.p_exist;
      return object.p_exist *
             (matched ? object.p_detect : 1.0 - object.p_detect);
    }));
  }

  Result result;
  if (graph.empty()) return result;

  // MAP and marginals
  const DiscreteValues map = graph.optimize();
  const gtsam::DiscreteMarginals marginals(graph);
  for (size_t d = 0; d < D; d++) {
    const DiscreteKey key = associationKey(d, J);
    const size_t a = map.at(key.first);
    result.association.push_back(a == kNewValue       ? kNew
                                 : a == kClutterValue ? kClutter
                                                      : static_cast<int>(a));
    result.marginals.push_back(marginals.marginalProbabilities(key));
    result.p_association.push_back(result.marginals.back()(a));
  }
  for (size_t j = 0; j < J; j++) {
    const DiscreteKey key = existenceKey(j);
    result.present.push_back(map.at(key.first) == 1);
    result.p_present.push_back(marginals.marginalProbabilities(key)(1));
  }
  return result;
}

}  // namespace dyno
