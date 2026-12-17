/*
 *   Copyright (c) 2023 ACFR-RPG, University of Sydney, Jesse Morris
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

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <gtsam/base/Matrix.h>
#include <gtsam/base/treeTraversal-inst.h>
#include <gtsam/geometry/Cal3_S2Stereo.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearEquality.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/utilities.h>
#include <gtsam/slam/StereoFactor.h>
#include <gtsam/slam/dataset.h>
#include <gtsam_unstable/slam/PoseToPointFactor.h>
#include <tbb/task_group.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <eigen3/unsupported/Eigen/KroneckerProduct>
#include <eigen3/unsupported/Eigen/MatrixFunctions>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#include <opencv4/opencv2/opencv.hpp>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "dynosam/backend/BackendDefinitions.hpp"
#include "dynosam_common/logger/Logger.hpp"
#include "dynosam_common/utils/FileSystem.hpp"
#include "dynosam_common/viz/Colour.hpp"
#include "dynosam_cv/CvUtils.hpp"
#include "dynosam_opt/FactorGraphTools.hpp"
#include "dynosam_sensors/ImageTypes.hpp"

std::vector<gtsam::Point3> createPoints() {
  // Create the set of ground-truth landmarks
  std::vector<gtsam::Point3> points;
  points.push_back(gtsam::Point3(10.0, 10.0, 10.0));
  points.push_back(gtsam::Point3(-10.0, 10.0, 10.0));
  points.push_back(gtsam::Point3(-10.0, -10.0, 10.0));
  points.push_back(gtsam::Point3(10.0, -10.0, 10.0));
  points.push_back(gtsam::Point3(10.0, 10.0, -10.0));
  points.push_back(gtsam::Point3(-10.0, 10.0, -10.0));
  points.push_back(gtsam::Point3(-10.0, -10.0, -10.0));
  points.push_back(gtsam::Point3(10.0, -10.0, -10.0));

  return points;
}

/* ************************************************************************* */
std::vector<gtsam::Pose3> createPoses(
    const gtsam::Pose3& init = gtsam::Pose3(gtsam::Rot3::Ypr(M_PI / 2, 0,
                                                             -M_PI / 2),
                                            gtsam::Point3(30, 0, 0)),
    const gtsam::Pose3& delta = gtsam::Pose3(
        gtsam::Rot3::Ypr(0, -M_PI / 4, 0),
        gtsam::Point3(sin(M_PI / 4) * 30, 0, 30 * (1 - sin(M_PI / 4)))),
    int steps = 8) {
  // Create the set of ground-truth poses
  // Default values give a circular trajectory, radius 30 at pi/4 intervals,
  // always facing the circle center
  std::vector<gtsam::Pose3> poses;
  int i = 1;
  poses.push_back(init);
  for (; i < steps; ++i) {
    poses.push_back(poses[i - 1].compose(delta));
  }

  return poses;
}

cv::Mat GetSquareImage(const cv::Mat& img, int target_width = 500) {
  int width = img.cols, height = img.rows;

  cv::Mat square = cv::Mat::zeros(target_width, target_width, img.type());

  int max_dim = (width >= height) ? width : height;
  float scale = ((float)target_width) / max_dim;
  cv::Rect roi;
  if (width >= height) {
    roi.width = target_width;
    roi.x = 0;
    roi.height = height * scale;
    roi.y = (target_width - roi.height) / 2;
  } else {
    roi.y = 0;
    roi.height = target_width;
    roi.width = width * scale;
    roi.x = (target_width - roi.width) / 2;
  }

  cv::resize(img, square(roi), roi.size());

  return square;
}

// we need compose, inverse (and thats it?)

template <typename T>
struct indexed_transform_traits;

// actually just want this for Pose operations, i guess? Do I both generalising?
//  this should happily cover all Eigen stuff as well :)
template <typename T, class = typename std::enable_if<is_gtsam_value_v<T>>>
struct GtsamIndexedTransformTraits {
  static T Inverse(const T& t) { return gtsam::traits<T>::Inverse(t); }

  static T Compose(const T& g, const T& h) {
    return gtsam::traits<T>::Compose(g, h);
  }
};
template <typename T>
struct indexed_transform_traits : GtsamIndexedTransformTraits<T> {};

/**
 * @brief Pose class that add the 3-indexed notation from the "Pose changes
 * from a different point of view" paper
 *
 */
template <typename T>
class IndexedTransform {
 public:
  using This = IndexedTransform<T>;

  // Top left index representing observing frame
  std::string tl;
  // Bottom left index, representing from frame
  std::string bl{};
  // Bottom right index, representing to frame
  std::string br{};
  // Data
  T transform;

  IndexedTransform(const std::string& top_left, const std::string& bottom_left,
                   const std::string& bottom_right, const T& t)
      : tl(top_left), bl(bottom_left), br(bottom_right), transform(t) {}

  const std::string& Origin() const { return tl; }
  const std::string& From() const { return bl; }
  const std::string& To() const { return br; }

  /**
   * @brief Returns true if the captured data represents a pose or a motion.
   * As per Equation 10 and 11 we can, if the top left and bottom left notation
   * is the same, it can be re-written in the ususal two index form
   *
   * @return true
   * @return false
   */
  inline bool isCoordinateTransform() const { return tl == bl; }

  operator T() { return transform; }

  This compose(const This& t) const {
    // T new_transform = transform * t.transform;
    T new_transform =
        indexed_transform_traits<T>::Compose(transform, t.transform);

    // if this is relative (left hand side), both must be relative
    if (isCoordinateTransform()) {
      if (!t.isCoordinateTransform()) {
        throw std::runtime_error("");
      } else {
        // check that the coordinates match
        if (br != t.tl) {
          // throw exception
          throw std::runtime_error("");
        }

        // transform is good, update the bottom right frame (to frame)
        std::string new_br = t.br;
        return IndexedTransform(tl, bl, new_br, new_transform);
      }
    } else {
      // we are global motion
      // if this is global (left hand side), the RHS (t) can be either relative
      // or global as long as the transforms match up
      // t's origin must match this (LHS) origin
      // t's to frame must match this (LHS) from frame
      if ((t.Origin() != Origin()) || (t.To() != From())) {
        throw std::runtime_error("");
      }

      if (t.isCoordinateTransform()) {
        std::string new_bl = t.From();
        // this should match the origin
        assert(new_bl == Origin());
        std::string new_br = t.To();
        return IndexedTransform(Origin(), new_bl, new_br, new_transform);
      } else {
        std::string new_bl = t.From();
        std::string new_br = From();
        return IndexedTransform(Origin(), new_bl, new_br, new_transform);
      }
    }
  }

  This operator*(const This& t) const { return compose(t); }

  This decompose(const This& t) const { return inverse().compose(t); }

  // update this one?
  // maybe an invert and inverse (invert operates on this one)
  This inverse() const {
    This tmp = *this;
    tmp.transform = indexed_transform_traits<T>::Inverse(transform);

    // always swap bottom index's
    std::swap(tmp.bl, tmp.br);

    // coordinate transform, this we also update the top left with the new
    // bottom left
    if (isCoordinateTransform()) {
      tmp.tl = tmp.bl;
    }
    return tmp;
  }
};

TEST(CodeConcepts, threeIndexNotationRelativeInverse) {
  gtsam::Pose3 A_B(gtsam::Rot3::Rodrigues(0.1, -0.2, 0.01),
                   gtsam::Point3(0.5, 3, 1));
  IndexedTransform<gtsam::Pose3> a_b("a", "a", "b", A_B);
  EXPECT_TRUE(a_b.isCoordinateTransform());

  auto b_a = a_b.inverse();
  EXPECT_EQ(b_a.Origin(), "b");
  EXPECT_EQ(b_a.From(), "b");
  EXPECT_EQ(b_a.To(), "a");

  EXPECT_EQ(a_b.Origin(), "a");
  EXPECT_EQ(a_b.From(), "a");
  EXPECT_EQ(a_b.To(), "b");

  EXPECT_TRUE(b_a.isCoordinateTransform());
  EXPECT_TRUE(gtsam::assert_equal(A_B.inverse(), b_a.transform));
}

// TODO: this is not correct!!!
TEST(CodeConcepts, threeIndexNotationAbsoluteInverse) {
  gtsam::Pose3 W_AB(gtsam::Rot3::Rodrigues(0.1, -0.2, 0.01),
                    gtsam::Point3(0.5, 3, 1));
  IndexedTransform<gtsam::Pose3> w_ab("w", "a", "b", W_AB);
  EXPECT_FALSE(w_ab.isCoordinateTransform());

  auto w_ba = w_ab.inverse();
  EXPECT_EQ(w_ba.Origin(), "w");
  EXPECT_EQ(w_ba.From(), "b");
  EXPECT_EQ(w_ba.To(), "a");

  EXPECT_EQ(w_ab.Origin(), "w");
  EXPECT_EQ(w_ab.From(), "a");
  EXPECT_EQ(w_ab.To(), "b");

  EXPECT_FALSE(w_ba.isCoordinateTransform());
  EXPECT_TRUE(gtsam::assert_equal(W_AB.inverse(), w_ba.transform));
}

TEST(CodeConcepts, threeIndexNotationRelativeComposition) {
  gtsam::Pose3 A(gtsam::Rot3::Rodrigues(0.3, 2, 3), gtsam::Point3(1, 2, 2));
  gtsam::Pose3 A_B(gtsam::Rot3::Rodrigues(0.1, -0.2, 0.01),
                   gtsam::Point3(0.5, 3, 1));
  IndexedTransform<gtsam::Pose3> a("w", "w", "a", A);
  IndexedTransform<gtsam::Pose3> a_b("a", "a", "b", A_B);

  auto result = a * a_b;
  EXPECT_EQ(result.Origin(), "w");
  EXPECT_EQ(result.From(), "w");
  EXPECT_EQ(result.To(), "b");
  EXPECT_TRUE(gtsam::assert_equal(A * A_B, result.transform));
}

// previsitor
struct Node {
  void operator()(const boost::shared_ptr<gtsam::ISAM2Clique>& clique) {
    auto conditional = clique->conditional();
    // it is FACTOR::const_iterator
    for (auto it = conditional->beginFrontals();
         it != conditional->endFrontals(); it++) {
      LOG(INFO) << dyno::DynosamKeyFormatter(*it);
    }
  }
};

#include <gtsam/base/SymmetricBlockMatrix.h>

TEST(CodeConcepts, WTFSymetricBlockMatrix) {
  gtsam::SymmetricBlockMatrix testBlockMatrix(
      std::vector<size_t>{3, 2, 1},
      (gtsam::Matrix(6, 6) << 1, 2, 3, 4, 5, 6, 2, 8, 9, 10, 11, 12, 3, 9, 15,
       16, 17, 18, 4, 10, 16, 22, 23, 24, 5, 11, 17, 23, 29, 30, 6, 12, 18, 24,
       30, 36)
          .finished());

  gtsam::Matrix b1 = testBlockMatrix.diagonalBlock(0);
  gtsam::Matrix b2 = testBlockMatrix.diagonalBlock(1);
  gtsam::Matrix b3 = testBlockMatrix.diagonalBlock(2);
  LOG(INFO) << b1;
  LOG(INFO) << b2;
  LOG(INFO) << b3;

  gtsam::Matrix adjoint_view = testBlockMatrix.selfadjointView();
  LOG(INFO) << adjoint_view;
}

static void printSymbolicTreeHelper(
    const gtsam::ISAM2Clique::shared_ptr& clique,
    const std::string indent = "") {
  // Print the current clique
  std::cout << indent << "P( ";
  for (auto key : clique->conditional()->frontals()) {
    std::cout << dyno::DynosamKeyFormatter(key) << " ";
  }
  if (clique->conditional()->nrParents() > 0) std::cout << "| ";
  for (auto key : clique->conditional()->parents()) {
    std::cout << dyno::DynosamKeyFormatter(key) << " ";
  }
  std::cout << ")" << std::endl;

  // Recursively print all of the children
  for (const gtsam::ISAM2Clique::shared_ptr& child : clique->children) {
    printSymbolicTreeHelper(child, indent + " ");
  }
}

static void printSymbolTree(const gtsam::ISAM2& isam,
                            const std::string& label) {
  std::cout << label << std::endl;
  if (!isam.roots().empty()) {
    for (const gtsam::ISAM2::sharedClique& root : isam.roots()) {
      printSymbolicTreeHelper(root);
    }
  } else
    std::cout << "{Empty Tree}" << std::endl;
}

TEST(CodeConcepts, testConnectivityISAM2) {
  using namespace gtsam;
  using namespace std;

  class CustomErrorFactor : public NoiseModelFactor3<Point3, Point3, Point3> {
   public:
    Point3 measurement;
    CustomErrorFactor(Key key1, Key key2, Key key3,
                      const SharedNoiseModel& model, const Point3& measurement)
        : NoiseModelFactor3(model, key1, key2, key3),
          measurement(measurement) {}

    Vector evaluateError(
        const Point3& m, const Point3& h, const Point3& x,
        boost::optional<Matrix&> H1 = boost::none,
        boost::optional<Matrix&> H2 = boost::none,
        boost::optional<Matrix&> H3 = boost::none) const override {
      Vector3 error = (x + h + m) - measurement;
      if (H1) *H1 = Matrix3::Identity();
      if (H2) *H2 = Matrix3::Identity();
      if (H3) *H3 = Matrix3::Identity();
      return error;
    }
  };

  class SmoothBrainFactor : public NoiseModelFactor3<Point3, Point3, Point3> {
   public:
    Point3 measurement;
    SmoothBrainFactor(Key key1, Key key2, Key key3,
                      const SharedNoiseModel& model, const Point3& measurement)
        : NoiseModelFactor3(model, key1, key2, key3),
          measurement(measurement) {}

    Vector evaluateError(
        const Point3& hm2, const Point3& hm1, const Point3& h,
        boost::optional<Matrix&> H1 = boost::none,
        boost::optional<Matrix&> H2 = boost::none,
        boost::optional<Matrix&> H3 = boost::none) const override {
      Vector3 error = (hm2 + hm1 + h) - measurement;
      if (H1) *H1 = Matrix3::Identity();
      if (H2) *H2 = Matrix3::Identity();
      if (H3) *H3 = Matrix3::Identity();
      return error;
    }
  };

  ISAM2Params isam_params;
  isam_params.enableDetailedResults = true;
  isam_params.relinearizeSkip = 1;
  ISAM2 isam2(isam_params);
  auto noise_model = noiseModel::Isotropic::Sigma(3, 4);
  auto prior_noise = noiseModel::Isotropic::Sigma(3, 0.1);

  gtsam::ISAM2Result result;

  auto make_measurement = [](Point3 x, Point3 h, Point3 m) {
    return x + h + m;
  };

  auto update_and_save =
      [](gtsam::ISAM2& isam2, const NonlinearFactorGraph& graph,
         const Values& values, int frame) -> gtsam::ISAM2Result {
    FastList<Key> norelin_keys{Symbol('x', frame)};
    ISAM2UpdateParams up;
    up.noRelinKeys = norelin_keys;

    auto result = isam2.update(graph, values, up);
    isam2.getFactorsUnsafe().saveGraph(
        dyno::getOutputFilePath("test_tree" + std::to_string(frame) + ".dot"),
        DefaultKeyFormatter);

    if (!isam2.empty()) {
      dyno::factor_graph_tools::saveBayesTree(
          isam2,
          dyno::getOutputFilePath("test_bayes_inc_tree_k" +
                                  std::to_string(frame) + ".dot"),
          DefaultKeyFormatter);
    }
    result.print("Result= ");

    PrintKeyVector(result.observedKeys, "Observed Keys= ");
    PrintKeySet(result.markedKeys, "Marked Keys= ");
    PrintKeySet(result.unusedKeys, "Unused Keys= ");
    // LOG(INFO) << "Observed keys " <<
    // dyno::container_to_string(result.observedKeys); LOG(INFO) << "Marked keys
    // " << dyno::container_to_string(result.markedKeys); LOG(INFO) << "Unused
    // keys " << dyno::container_to_string(result.unusedKeys);

    printSymbolTree(isam2, "TREE");

    return result;
  };

  Symbol key_x1('x', 1), key_h1('h', 1), key_m1('m', 1), key_m2('m', 2);
  Point3 x1(1, 2, 3), h1(1, 1, 1), m1(1, 2, 3), m2(2, 3, 4);

  NonlinearFactorGraph graph;
  Values values;
  graph.add(PriorFactor<Point3>(key_x1, x1, prior_noise));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m1, key_x1, key_h1, noise_model, make_measurement(x1, h1, m1)));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m2, key_x1, key_h1, noise_model, make_measurement(x1, h1, m2)));
  values.insert(key_m1, m1);
  values.insert(key_x1, x1);
  values.insert(key_h1, h1);
  values.insert(key_m2, m2);
  graph.add(PriorFactor<Point3>(key_h1, h1, prior_noise));

  update_and_save(isam2, graph, values, 1);
  cout << "Updated frame 1" << endl;

  Symbol key_x2('x', 2), key_h2('h', 2);
  Point3 x2(2, 2, 2), h2(1, 1, 4);
  graph = NonlinearFactorGraph();
  values = Values();
  values.insert(key_x2, x2);
  values.insert(key_h2, h2);
  graph.add(PriorFactor<Point3>(key_x2, x2, prior_noise));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m1, key_x2, key_h2, noise_model, make_measurement(x2, h2, m1)));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m2, key_x2, key_h2, noise_model, make_measurement(x2, h2, m2)));
  update_and_save(isam2, graph, values, 2);
  // result = isam2.update(graph, values);
  cout << "Updated frame 2" << endl;

  Symbol key_x3('x', 3), key_h3('h', 3), key_m3('m', 3);
  Point3 x3(1, 1, 1), h3(1, 1, 4), m3(1, 5, 1);
  graph = NonlinearFactorGraph();
  values = Values();
  values.insert(key_x3, x3);
  values.insert(key_h3, h3);
  values.insert(key_m3, m3);
  graph.add(PriorFactor<Point3>(key_x3, x3, prior_noise));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m1, key_x3, key_h3, noise_model, make_measurement(x3, h3, m1)));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m2, key_x3, key_h3, noise_model, make_measurement(x3, h3, m2)));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m3, key_x3, key_h3, noise_model, make_measurement(x3, h3, m3)));
  graph.add(boost::make_shared<SmoothBrainFactor>(
      key_h1, key_h2, key_h3, noise_model, make_measurement(h1, h2, h3)));

  update_and_save(isam2, graph, values, 3);
  // result = isam2.update(graph, values);
  cout << "Updated frame 3" << endl;

  // frame 4
  Symbol key_x4('x', 4), key_h4('h', 4);
  Point3 x4(1, 1, 1), h4(1, 1, 4);
  graph = NonlinearFactorGraph();
  values = Values();
  values.insert(key_x4, x4);
  values.insert(key_h4, h4);
  graph.add(PriorFactor<Point3>(key_x4, x4, prior_noise));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m1, key_x4, key_h4, noise_model, make_measurement(x4, h4, m1)));
  graph.add(boost::make_shared<CustomErrorFactor>(
      key_m3, key_x4, key_h4, noise_model, make_measurement(x4, h4, m3)));
  graph.add(boost::make_shared<SmoothBrainFactor>(
      key_h2, key_h3, key_h4, noise_model, make_measurement(h2, h3, h4)));
  // result = isam2.update(graph, values);
  update_and_save(isam2, graph, values, 4);
}

// test get unique labels speed
#include <algorithm>
#include <chrono>
#include <execution>
#include <future>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <random>
#include <set>
#include <thread>
#include <unordered_set>
#include <vector>

// Method 1: Using std::set
std::vector<int> getUniqueLabels(const cv::Mat& mask) {
  std::set<int> uniqueLabels;

  for (int i = 0; i < mask.rows; ++i) {
    const int* row = mask.ptr<int>(i);
    for (int j = 0; j < mask.cols; ++j) {
      uniqueLabels.insert(row[j]);
    }
  }

  return std::vector<int>(uniqueLabels.begin(), uniqueLabels.end());
}

// Method 2: Using std::unordered_set
std::vector<int> getUniqueLabelsFast(const cv::Mat& mask) {
  std::unordered_set<int> uniqueLabels;

  const int* data = reinterpret_cast<const int*>(mask.data);
  int totalPixels = mask.rows * mask.cols;

  for (int i = 0; i < totalPixels; ++i) {
    uniqueLabels.insert(data[i]);
  }

  std::vector<int> result(uniqueLabels.begin(), uniqueLabels.end());
  std::sort(result.begin(), result.end());  // Sort for consistent comparison
  return result;
}

// Method 3: OpenCV's Built-in Approach (Original - Slow)
std::vector<int> getUniqueLabelsOpenCV(const cv::Mat& mask) {
  // Flatten to a single row vector for proper sorting
  cv::Mat flatMask = mask.reshape(1, 1);
  cv::Mat sortedMask;
  cv::sort(flatMask, sortedMask, cv::SORT_ASCENDING);

  std::vector<int> unique;
  if (sortedMask.cols == 0) return unique;

  int lastVal = sortedMask.at<int>(0, 0);
  unique.push_back(lastVal);

  for (int i = 1; i < sortedMask.cols; ++i) {
    int currentVal = sortedMask.at<int>(0, i);
    if (currentVal != lastVal) {
      unique.push_back(currentVal);
      lastVal = currentVal;
    }
  }

  return unique;
}

// Method 3a: OpenCV with std::sort (Much Faster)
std::vector<int> getUniqueLabelsOpenCVFast(const cv::Mat& mask) {
  // Copy data to std::vector for faster sorting
  std::vector<int> data;
  data.reserve(mask.rows * mask.cols);

  const int* ptr = reinterpret_cast<const int*>(mask.data);
  int totalPixels = mask.rows * mask.cols;

  for (int i = 0; i < totalPixels; ++i) {
    data.push_back(ptr[i]);
  }

  // std::sort is typically faster than cv::sort
  std::sort(data.begin(), data.end());

  // Remove duplicates
  std::vector<int> unique;
  if (!data.empty()) {
    unique.push_back(data[0]);
    for (size_t i = 1; i < data.size(); ++i) {
      if (data[i] != data[i - 1]) {
        unique.push_back(data[i]);
      }
    }
  }

  return unique;
}

// Method 5c: Row-parallel processing
std::vector<int> getUniqueLabelsRowParallel(const cv::Mat& mask) {
  const int numThreads =
      std::min(std::thread::hardware_concurrency(), (unsigned int)mask.rows);
  const int rowsPerThread = mask.rows / numThreads;

  std::vector<std::future<std::unordered_set<int>>> futures;

  // Launch threads to process row chunks
  for (int t = 0; t < numThreads; ++t) {
    int startRow = t * rowsPerThread;
    int endRow = (t == numThreads - 1) ? mask.rows : (t + 1) * rowsPerThread;

    futures.push_back(
        std::async(std::launch::async, [&mask, startRow, endRow]() {
          std::unordered_set<int> localUnique;
          for (int row = startRow; row < endRow; ++row) {
            const int* rowPtr = mask.ptr<int>(row);
            for (int col = 0; col < mask.cols; ++col) {
              localUnique.insert(rowPtr[col]);
            }
          }
          return localUnique;
        }));
  }

  // Merge results
  std::unordered_set<int> globalUnique;
  for (auto& future : futures) {
    auto localSet = future.get();
    globalUnique.insert(localSet.begin(), localSet.end());
  }

  // Convert to sorted vector
  std::vector<int> result(globalUnique.begin(), globalUnique.end());
  // std::sort(result.begin(), result.end());

  return result;
}

// Method 3b: OpenCV with partial sort optimization
std::vector<int> getUniqueLabelsOpenCVPartial(const cv::Mat& mask) {
  std::unordered_set<int> uniqueSet;

  const int* ptr = reinterpret_cast<const int*>(mask.data);
  int totalPixels = mask.rows * mask.cols;

  // First pass: collect unique values (no sorting needed)
  for (int i = 0; i < totalPixels; ++i) {
    uniqueSet.insert(ptr[i]);
  }

  // Convert to sorted vector
  std::vector<int> unique(uniqueSet.begin(), uniqueSet.end());
  std::sort(unique.begin(), unique.end());

  return unique;
}

// Method 4: Histogram-based
std::vector<int> getUniqueLabelsHistogram(const cv::Mat& mask,
                                          int maxLabel = 1000) {
  std::vector<bool> present(maxLabel + 1, false);

  const int* data = reinterpret_cast<const int*>(mask.data);
  int totalPixels = mask.rows * mask.cols;

  for (int i = 0; i < totalPixels; ++i) {
    if (data[i] <= maxLabel && data[i] >= 0) {
      present[data[i]] = true;
    }
  }

  std::vector<int> unique;
  for (int i = 0; i <= maxLabel; ++i) {
    if (present[i]) {
      unique.push_back(i);
    }
  }

  return unique;
}

// Function to create a synthetic instance segmentation mask
cv::Mat createTestMask(int width, int height, int numLabels) {
  cv::Mat mask(height, width, CV_32SC1);

  std::random_device rd;
  std::mt19937 gen(42);  // Fixed seed for reproducibility
  std::uniform_int_distribution<int> labelDist(0, numLabels - 1);

  // Fill with random labels to simulate instance segmentation
  for (int i = 0; i < height; ++i) {
    int* row = mask.ptr<int>(i);
    for (int j = 0; j < width; ++j) {
      row[j] = labelDist(gen);
    }
  }

  // Add some larger regions to make it more realistic
  for (int region = 0; region < numLabels / 4; ++region) {
    std::uniform_int_distribution<int> xDist(50, width - 100);
    std::uniform_int_distribution<int> yDist(50, height - 100);
    std::uniform_int_distribution<int> sizeDist(20, 80);

    int x = xDist(gen);
    int y = yDist(gen);
    int w = sizeDist(gen);
    int h = sizeDist(gen);
    int label = labelDist(gen);

    cv::Rect rect(x, y, std::min(w, width - x), std::min(h, height - y));
    mask(rect) = label;
  }

  return mask;
}

// Benchmark function
template <typename Func>
double benchmarkFunction(Func func, const cv::Mat& mask,
                         const std::string& name, int iterations = 100) {
  auto start = std::chrono::high_resolution_clock::now();

  std::vector<int> result;
  for (int i = 0; i < iterations; ++i) {
    result = func(mask);
  }

  auto end = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  double avgTime = duration.count() / static_cast<double>(iterations);
  std::cout << name << ":\n";
  std::cout << "  Average time: " << avgTime << " microseconds\n";
  std::cout << "  Found " << result.size() << " unique labels\n";
  std::cout << "  First 10 labels: ";
  for (size_t i = 0; i < std::min(size_t(10), result.size()); ++i) {
    std::cout << result[i] << " ";
  }
  std::cout << "\n\n";

  return avgTime;
}

TEST(CodeConcepts, uniqueLabelSpeed) {
  // / Test parameters
  const int width = 640;
  const int height = 480;
  const int numLabels = 6;
  const int iterations = 100;

  // Create test mask
  cv::Mat testMask = createTestMask(width, height, numLabels);

  std::cout << "Running benchmarks (" << iterations << " iterations each):\n\n";

  // Benchmark all methods
  std::vector<std::pair<std::string, double>> results;

  results.push_back(
      {"Method 1 (std::set)",
       benchmarkFunction(
           [](const cv::Mat& mask) { return getUniqueLabels(mask); }, testMask,
           "Method 1 (std::set)", iterations)});

  results.push_back(
      {"Method 2 (std::unordered_set)",
       benchmarkFunction(
           [](const cv::Mat& mask) { return getUniqueLabelsFast(mask); },
           testMask, "Method 2 (std::unordered_set)", iterations)});

  results.push_back(
      {"Method 3 (OpenCV sort - Original)",
       benchmarkFunction(
           [](const cv::Mat& mask) { return getUniqueLabelsOpenCV(mask); },
           testMask, "Method 3 (OpenCV sort - Original)", iterations)});

  results.push_back(
      {"Method 3a (OpenCV + std::sort)",
       benchmarkFunction(
           [](const cv::Mat& mask) { return getUniqueLabelsOpenCVFast(mask); },
           testMask, "Method 3a (OpenCV + std::sort)", iterations)});

  results.push_back(
      {"Method 3b (OpenCV partial sort)",
       benchmarkFunction(
           [](const cv::Mat& mask) {
             return getUniqueLabelsOpenCVPartial(mask);
           },
           testMask, "Method 3b (OpenCV partial sort)", iterations)});

  results.push_back({"Method 4 (Histogram)",
                     benchmarkFunction(
                         [](const cv::Mat& mask) {
                           return getUniqueLabelsHistogram(mask, 1000);
                         },
                         testMask, "Method 4 (Histogram)", iterations)});

  results.push_back(
      {"Method 5 (Row-parallel)",
       benchmarkFunction(
           [](const cv::Mat& mask) { return getUniqueLabelsRowParallel(mask); },
           testMask, "Method 5 (Row-Parallel)", iterations)});

  // Sort results by performance
  std::sort(results.begin(), results.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });

  std::cout << "=== PERFORMANCE RANKING (fastest to slowest) ===\n";
  for (size_t i = 0; i < results.size(); ++i) {
    std::cout << (i + 1) << ". " << results[i].first << ": "
              << results[i].second << " μs\n";
  }

  // Calculate speedup
  std::cout << "\n=== SPEEDUP FACTORS ===\n";
  double slowest = results.back().second;
  for (const auto& result : results) {
    double speedup = slowest / result.second;
    std::cout << result.first << ": " << speedup << "x faster than slowest\n";
  }

  // Verify all methods produce the same results
  std::cout << "\n=== CORRECTNESS VERIFICATION ===\n";
  auto result1 = getUniqueLabels(testMask);
  auto result2 = getUniqueLabelsFast(testMask);
  auto result3 = getUniqueLabelsOpenCV(testMask);
  auto result3a = getUniqueLabelsOpenCVFast(testMask);
  auto result3b = getUniqueLabelsOpenCVPartial(testMask);
  auto result4 = getUniqueLabelsHistogram(testMask, 1000);
  auto result5 = getUniqueLabelsRowParallel(testMask);

  std::sort(result1.begin(), result1.end());
  std::sort(result2.begin(), result2.end());
  std::sort(result3.begin(), result3.end());
  std::sort(result3a.begin(), result3a.end());
  std::sort(result3b.begin(), result3b.end());
  std::sort(result4.begin(), result4.end());
  std::sort(result5.begin(), result5.end());

  bool allMatch = (result1 == result2) && (result2 == result3) &&
                  (result3 == result3a) && (result3a == result3b) &&
                  (result3b == result4) && (result4 == result5);
  std::cout << "All methods produce identical results: "
            << (allMatch ? "YES" : "NO") << "\n";

  if (!allMatch) {
    std::cout << "Result sizes: " << result1.size() << ", " << result2.size()
              << ", " << result3.size() << ", " << result3a.size() << ", "
              << result3b.size() << ", " << result4.size() << ", "
              << result5.size() << "\n";
  }
}

struct CameraPose {
  int value = 0;
};

struct Timing {
  std::chrono::steady_clock::time_point start;
  std::chrono::steady_clock::time_point camera_done;
  std::chrono::steady_clock::time_point first_object_motion;
  std::chrono::steady_clock::time_point last_object_motion;
  std::chrono::steady_clock::time_point end;
};

CameraPose estimateCameraPose() {
  // Simulate expensive camera-pose estimation.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));

  return CameraPose{42};
}

void prepareObjectMeasurements(dyno::ObjectId /*object_id*/) {
  // Simulate work that does not require the camera pose.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

CameraPose estimateObjectMotion(dyno::ObjectId object_id,
                                const CameraPose& camera_pose) {
  // Simulate object-motion estimation.
  std::this_thread::sleep_for(std::chrono::milliseconds(30));

  return CameraPose{camera_pose.value + static_cast<int>(object_id)};
}

/**
 * This gives you a particularly nice sanity check:

```text
Sequential
  camera       100 ms
  objects      200 ms
  total        300 ms

TBB
  camera       100 ms
  object prep   20 ms   ← overlaps camera
  object motion 30 ms   ← objects overlap each other
  total        ~130 ms
```

So you're testing **both things you care about**: the synchronization is
correct, and the synchronization isn't preventing the intended parallelism.
 *
 */
TEST(CodeConcepts, CameraPoseSynchronizesObjectMotionWithTBBTaskGroup) {
  constexpr int kNumObjects = 4;

  // ==========================================================================
  // Sequential baseline
  // ==========================================================================

  CameraPose sequential_camera_pose;
  std::vector<CameraPose> sequential_object_motions(kNumObjects);

  const auto sequential_start = std::chrono::steady_clock::now();

  sequential_camera_pose = estimateCameraPose();

  const auto sequential_camera_done = std::chrono::steady_clock::now();

  for (dyno::ObjectId object_id(0); object_id < kNumObjects; ++object_id) {
    prepareObjectMeasurements(object_id);

    sequential_object_motions[static_cast<size_t>(object_id)] =
        estimateObjectMotion(object_id, sequential_camera_pose);
  }

  const auto sequential_end = std::chrono::steady_clock::now();

  // --------------------------------------------------------------------------
  // Sequential correctness.
  // --------------------------------------------------------------------------

  EXPECT_EQ(sequential_camera_pose.value, 42);

  for (dyno::ObjectId object_id(0); object_id < kNumObjects; ++object_id) {
    EXPECT_EQ(sequential_object_motions[static_cast<size_t>(object_id)].value,
              42 + object_id);
  }

  // --------------------------------------------------------------------------
  // Sequential timing.
  // --------------------------------------------------------------------------

  const auto sequential_camera_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          sequential_camera_done - sequential_start)
          .count();

  const auto sequential_object_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          sequential_end - sequential_camera_done)
          .count();

  const auto sequential_total_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(sequential_end -
                                                            sequential_start)
          .count();

  // ==========================================================================
  // TBB task-group version
  // ==========================================================================

  CameraPose camera_pose;

  std::mutex camera_pose_mutex;
  std::condition_variable camera_pose_cv;
  bool camera_pose_ready = false;

  std::vector<CameraPose> object_motions(kNumObjects);

  Timing timing;
  timing.start = std::chrono::steady_clock::now();

  tbb::task_group group;

  // --------------------------------------------------------------------------
  // Camera pose task.
  // --------------------------------------------------------------------------

  group.run([&] {
    const CameraPose pose = estimateCameraPose();

    {
      std::lock_guard<std::mutex> lock(camera_pose_mutex);

      camera_pose = pose;
      camera_pose_ready = true;
    }

    timing.camera_done = std::chrono::steady_clock::now();

    camera_pose_cv.notify_all();
  });

  // --------------------------------------------------------------------------
  // Object motion tasks.
  // --------------------------------------------------------------------------

  for (dyno::ObjectId object_id(0); object_id < kNumObjects; ++object_id) {
    group.run([&, object_id] {
      // Can execute concurrently with camera-pose estimation.
      prepareObjectMeasurements(object_id);

      // Wait until the camera pose has been published.
      {
        std::unique_lock<std::mutex> lock(camera_pose_mutex);

        camera_pose_cv.wait(lock, [&] { return camera_pose_ready; });
      }

      const auto motion_start = std::chrono::steady_clock::now();

      // Record the first object motion.
      {
        std::lock_guard<std::mutex> lock(camera_pose_mutex);

        if (timing.first_object_motion ==
            std::chrono::steady_clock::time_point{}) {
          timing.first_object_motion = motion_start;
        }
      }

      object_motions[static_cast<size_t>(object_id)] =
          estimateObjectMotion(object_id, camera_pose);

      const auto motion_end = std::chrono::steady_clock::now();

      {
        std::lock_guard<std::mutex> lock(camera_pose_mutex);

        timing.last_object_motion =
            std::max(timing.last_object_motion, motion_end);
      }
    });
  }

  group.wait();

  timing.end = std::chrono::steady_clock::now();

  // --------------------------------------------------------------------------
  // TBB correctness.
  // --------------------------------------------------------------------------

  EXPECT_TRUE(camera_pose_ready);
  EXPECT_EQ(camera_pose.value, 42);

  for (dyno::ObjectId object_id(0); object_id < kNumObjects; ++object_id) {
    EXPECT_EQ(object_motions[static_cast<size_t>(object_id)].value,
              42 + object_id);
  }

  // --------------------------------------------------------------------------
  // TBB timing.
  // --------------------------------------------------------------------------

  const auto tbb_total_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(timing.end -
                                                            timing.start)
          .count();

  const auto camera_to_first_motion_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          timing.first_object_motion - timing.camera_done)
          .count();

  const auto object_motion_span_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          timing.last_object_motion - timing.first_object_motion)
          .count();

  // ==========================================================================
  // Print comparison
  // ==========================================================================

  std::cout << "\nCamera pose / object motion timing:\n"
            << "\nSequential:\n"
            << "  camera:               " << sequential_camera_ms << " ms\n"
            << "  objects:              " << sequential_object_ms << " ms\n"
            << "  total:                " << sequential_total_ms << " ms\n"
            << "\nTBB task_group:\n"
            << "  total:                " << tbb_total_ms << " ms\n"
            << "  camera -> first obj:  " << camera_to_first_motion_ms
            << " ms\n"
            << "  object motion span:   " << object_motion_span_ms << " ms\n";

  // ==========================================================================
  // Timing expectations
  // ==========================================================================

  // Sequential:
  //
  //   camera                  ~100 ms
  //   4 * (prepare + motion)  ~200 ms
  //   --------------------------------
  //   total                   ~300 ms
  //
  EXPECT_GE(sequential_total_ms, 250);
  EXPECT_LT(sequential_total_ms, 400);

  // TBB:
  //
  //   max(camera, preparation) + object motion
  //   = max(100, 20) + 30
  //   ~= 130 ms
  //
  EXPECT_LT(tbb_total_ms, 220);

  // Object motion cannot start before the camera pose is ready.
  EXPECT_GE(timing.first_object_motion, timing.camera_done);

  // The four 30 ms object-motion tasks should overlap.
  //
  // Serial execution would take ~120 ms.
  EXPECT_LT(object_motion_span_ms, 90);

  // ==========================================================================
  // Show the approximate speedup.
  // ==========================================================================

  const double speedup = static_cast<double>(sequential_total_ms) /
                         static_cast<double>(tbb_total_ms);

  std::cout << "  speedup:              " << speedup << "x\n";
}

using Vector3 = Eigen::Vector3d;
using Matrix3 = Eigen::Matrix3d;
using Matrix3Xd = Eigen::Matrix<double, 3, Eigen::Dynamic>;

using Points = std::vector<Vector3, Eigen::aligned_allocator<Vector3>>;

Points makePoints(std::size_t n) {
  Points points(n);

  std::mt19937 rng(42);
  std::uniform_real_distribution<double> dist(-10.0, 10.0);

  for (auto& p : points) {
    p << dist(rng), dist(rng), dist(rng);
  }

  return points;
}

void transformLoop(Points& points, const Matrix3& R, const Vector3& t) {
  for (auto& p : points) {
    p = R * p + t;
  }
}

void transformMap(Points& points, const Matrix3& R, const Vector3& t) {
  if (points.empty()) {
    return;
  }

  Eigen::Map<Matrix3Xd> P(points[0].data(), 3,
                          static_cast<Eigen::Index>(points.size()));

  P = R * P;
  P.colwise() += t;
}

double checksum(const Points& points) {
  double result = 0.0;

  for (const auto& p : points) {
    result += p.x() + 2.0 * p.y() + 3.0 * p.z();
  }

  return result;
}

template <typename Function>
double benchmark(const Points& input, const Matrix3& R, const Vector3& t,
                 Function&& function, int iterations) {
  Points points = input;

  // Warmup.
  for (int i = 0; i < 10; ++i) {
    function(points, R, t);
  }

  const auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < iterations; ++i) {
    function(points, R, t);
  }

  const auto end = std::chrono::steady_clock::now();

  // Prevent the compiler from eliminating the work.
  volatile double sink = checksum(points);
  (void)sink;

  return std::chrono::duration<double, std::nano>(end - start).count() /
         static_cast<double>(iterations);
}

TEST(CodeConceptsPerformanceBenchmarking, LoopAndMapProduceSameResult) {
  Matrix3 R;
  R << 0.8660254, -0.5, 0.0, 0.5, 0.8660254, 0.0, 0.0, 0.0, 1.0;

  const Vector3 t(1.5, -2.0, 3.0);

  for (const std::size_t n : {200, 500, 1000, 2000}) {
    const Points input = makePoints(n);

    Points loop_points = input;
    Points map_points = input;

    transformLoop(loop_points, R, t);
    transformMap(map_points, R, t);

    ASSERT_EQ(loop_points.size(), map_points.size());

    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_TRUE(loop_points[i].isApprox(map_points[i], 1e-12))
          << "Mismatch at index " << i << " for N=" << n;
    }
  }
}

TEST(CodeConceptsPerformanceBenchmarking, PerformanceLoopVsMap) {
  constexpr int kIterations = 5000;

  Matrix3 R;
  R << 0.8660254, -0.5, 0.0, 0.5, 0.8660254, 0.0, 0.0, 0.0, 1.0;

  const Vector3 t(1.5, -2.0, 3.0);

  std::cout << "\n";
  std::cout << "Eigen R*p + t benchmark\n";
  std::cout << "Iterations: " << kIterations << "\n\n";

  std::cout << std::setw(8) << "N" << std::setw(16) << "Loop [us]"
            << std::setw(16) << "Map [us]" << std::setw(14) << "Map/Loop"
            << "\n";

  std::cout << std::string(54, '-') << "\n";

  for (const std::size_t n : {200, 500, 1000, 2000}) {
    const Points input = makePoints(n);

    const double loop_ns = benchmark(input, R, t, transformLoop, kIterations);

    const double map_ns = benchmark(input, R, t, transformMap, kIterations);

    std::cout << std::setw(8) << n << std::setw(16) << loop_ns / 1000.0
              << std::setw(16) << map_ns / 1000.0 << std::setw(14)
              << map_ns / loop_ns << "\n";
  }

  std::cout << "\n";
}

using Key = std::size_t;

struct DummyNode {
  explicit DummyNode(Key id) : id(id) {}

  Key getId() const { return id; }

  Key id;
};

using DummyNodePtr = std::shared_ptr<DummyNode>;

struct NodeCompare {
  // enables heterogeneous lookup
  using is_transparent = void;

  bool operator()(const DummyNodePtr& lhs, const DummyNodePtr& rhs) const {
    return lhs->getId() < rhs->getId();
  }
  bool operator()(const DummyNodePtr& a, Key id) const {
    return a->getId() < id;
  }
  bool operator()(Key id, const DummyNodePtr& a) const {
    return id < a->getId();
  }
};

using StdSet = std::set<DummyNodePtr, NodeCompare>;
using StdMap = std::map<Key, DummyNodePtr>;

constexpr std::size_t kNumNodes = 10000;
constexpr std::size_t kNumTrials = 100;

std::vector<DummyNodePtr> makeNodes() {
  std::vector<DummyNodePtr> nodes;
  nodes.reserve(kNumNodes);

  for (Key i = 0; i < kNumNodes; ++i) {
    nodes.push_back(std::make_shared<DummyNode>(i));
  }

  return nodes;
}

std::vector<Key> makeRandomKeys() {
  std::vector<Key> keys;
  keys.reserve(kNumNodes);

  for (Key i = 0; i < kNumNodes; ++i) {
    keys.push_back(i);
  }

  std::mt19937 rng(42);
  std::shuffle(keys.begin(), keys.end(), rng);

  return keys;
}

double elapsedMs(const auto& function) {
  const auto start = std::chrono::steady_clock::now();

  function();

  const auto end = std::chrono::steady_clock::now();

  return std::chrono::duration<double, std::milli>(end - start).count();
}

// -----------------------------------------------------------------------------
// Insert
// -----------------------------------------------------------------------------

TEST(SetVsMapBenchmark, Insert) {
  const auto nodes = makeNodes();
  const auto random_keys = makeRandomKeys();

  double set_time = 0.0;
  double map_time = 0.0;

  for (std::size_t trial = 0; trial < kNumTrials; ++trial) {
    set_time += elapsedMs([&] {
      StdSet set;

      for (const Key key : random_keys) {
        set.insert(nodes[key]);
      }

      ASSERT_EQ(set.size(), kNumNodes);
    });

    map_time += elapsedMs([&] {
      StdMap map;

      for (const Key key : random_keys) {
        map.emplace(key, nodes[key]);
      }

      ASSERT_EQ(map.size(), kNumNodes);
    });
  }

  std::cout << "\nSet vs Map - insert\n"
            << "  std::set: " << set_time / kNumTrials << " ms\n"
            << "  std::map: " << map_time / kNumTrials << " ms\n"
            << "  std::set speedup: " << map_time / set_time << "x\n"
            << "  std::map speedup: " << set_time / map_time << "x\n";
}

// -----------------------------------------------------------------------------
// Find
// -----------------------------------------------------------------------------

TEST(SetVsMapBenchmark, Find) {
  const auto nodes = makeNodes();
  const auto random_keys = makeRandomKeys();

  StdSet set;
  StdMap map;

  for (const auto& node : nodes) {
    set.insert(node);
    map.emplace(node->getId(), node);
  }

  volatile std::size_t set_found = 0;
  volatile std::size_t map_found = 0;

  double set_time = 0.0;
  double map_time = 0.0;

  for (std::size_t trial = 0; trial < kNumTrials; ++trial) {
    set_time += elapsedMs([&] {
      std::size_t found = 0;

      for (const Key key : random_keys) {
        auto lookup = nodes[key];

        if (set.find(lookup) != set.end()) {
          ++found;
        }
      }

      set_found = found;
    });

    map_time += elapsedMs([&] {
      std::size_t found = 0;

      for (const Key key : random_keys) {
        if (map.find(key) != map.end()) {
          ++found;
        }
      }

      map_found = found;
    });
  }

  ASSERT_EQ(set_found, kNumNodes);
  ASSERT_EQ(map_found, kNumNodes);

  std::cout << "\nSet vs Map - find\n"
            << "  std::set: " << set_time / kNumTrials << " ms\n"
            << "  std::map: " << map_time / kNumTrials << " ms\n"
            << "  std::set speedup: " << map_time / set_time << "x\n"
            << "  std::map speedup: " << set_time / map_time << "x\n";
}

// -----------------------------------------------------------------------------
// Iterate
// -----------------------------------------------------------------------------

TEST(SetVsMapBenchmark, Iterate) {
  const auto nodes = makeNodes();

  StdSet set;
  StdMap map;

  for (const auto& node : nodes) {
    set.insert(node);
    map.emplace(node->getId(), node);
  }

  volatile std::size_t set_sum = 0;
  volatile std::size_t map_sum = 0;

  double set_time = 0.0;
  double map_time = 0.0;

  for (std::size_t trial = 0; trial < kNumTrials; ++trial) {
    set_time += elapsedMs([&] {
      std::size_t sum = 0;

      for (const auto& node : set) {
        sum += node->getId();
      }

      set_sum = sum;
    });

    map_time += elapsedMs([&] {
      std::size_t sum = 0;

      for (const auto& [key, node] : map) {
        sum += key;
        static_cast<void>(node);
      }

      map_sum = sum;
    });
  }

  ASSERT_EQ(set_sum, map_sum);

  std::cout << "\nSet vs Map - iterate\n"
            << "  std::set: " << set_time / kNumTrials << " ms\n"
            << "  std::map: " << map_time / kNumTrials << " ms\n"
            << "  std::set speedup: " << map_time / set_time << "x\n"
            << "  std::map speedup: " << set_time / map_time << "x\n";
}

// TEST(CodeConcepts, getISAM2Ordering) {
//     using namespace gtsam;
//     Cal3_S2::shared_ptr K(new Cal3_S2(50.0, 50.0, 0.0, 50.0, 50.0));

//   // Define the camera observation noise model, 1 pixel stddev
//   auto measurementNoise = noiseModel::Isotropic::Sigma(2, 1.0);

//   // Create the set of ground-truth landmarks
//   std::vector<Point3> points = createPoints();

//   // Create the set of ground-truth poses
//   std::vector<Pose3> poses = createPoses();

//   // Create an iSAM2 object. Unlike iSAM1, which performs periodic batch
//   steps
//   // to maintain proper linearization and efficient variable ordering, iSAM2
//   // performs partial relinearization/reordering at each step. A parameter
//   // structure is available that allows the user to set various properties,
//   such
//   // as the relinearization threshold and type of linear solver. For this
//   // example, we we set the relinearization threshold small so the iSAM2
//   result
//   // will approach the batch result.
//   ISAM2Params parameters;
//   parameters.relinearizeThreshold = 0.01;
//   parameters.relinearizeSkip = 1;
//   ISAM2 isam(parameters);

//   // Create a Factor Graph and Values to hold the new data
//   NonlinearFactorGraph graph;
//   Values initialEstimate;

//   // Loop over the poses, adding the observations to iSAM incrementally
//   for (size_t i = 0; i < poses.size(); ++i) {
//     // Add factors for each landmark observation
//     for (size_t j = 0; j < points.size(); ++j) {
//       PinholeCamera<Cal3_S2> camera(poses[i], *K);
//       Point2 measurement = camera.project(points[j]);
//       graph.emplace_shared<GenericProjectionFactor<Pose3, Point3, Cal3_S2> >(
//           measurement, measurementNoise, Symbol('x', i), Symbol('l', j), K);
//     }

//     // Add an initial guess for the current pose
//     // Intentionally initialize the variables off from the ground truth
//     static Pose3 kDeltaPose(Rot3::Rodrigues(-0.1, 0.2, 0.25),
//                             Point3(0.05, -0.10, 0.20));
//     initialEstimate.insert(Symbol('x', i), poses[i] * kDeltaPose);

//     // If this is the first iteration, add a prior on the first pose to set
//     the
//     // coordinate frame and a prior on the first landmark to set the scale
//     Also,
//     // as iSAM solves incrementally, we must wait until each is observed at
//     // least twice before adding it to iSAM.
//     if (i == 0) {
//       // Add a prior on pose x0, 30cm std on x,y,z and 0.1 rad on
//       roll,pitch,yaw static auto kPosePrior = noiseModel::Diagonal::Sigmas(
//           (Vector(6) << Vector3::Constant(0.1), Vector3::Constant(0.3))
//               .finished());
//       graph.addPrior(Symbol('x', 0), poses[0], kPosePrior);

//       // Add a prior on landmark l0
//       static auto kPointPrior = noiseModel::Isotropic::Sigma(3, 0.1);
//       graph.addPrior(Symbol('l', 0), points[0], kPointPrior);

//       // Add initial guesses to all observed landmarks
//       // Intentionally initialize the variables off from the ground truth
//       static Point3 kDeltaPoint(-0.25, 0.20, 0.15);
//       for (size_t j = 0; j < points.size(); ++j)
//         initialEstimate.insert<Point3>(Symbol('l', j), points[j] +
//         kDeltaPoint);

//     } else {
//       // Update iSAM with the new factors
//       isam.update(graph, initialEstimate);
//       // Each call to iSAM2 update(*) performs one iteration of the iterative
//       // nonlinear solver. If accuracy is desired at the expense of time,
//       // update(*) can be called additional times to perform multiple
//       optimizer
//       // iterations every step.
//       isam.update();
//       Values currentEstimate = isam.calculateEstimate();

//       // Clear the factor graph and values for the next iteration
//       graph.resize(0);
//       initialEstimate.clear();
//     }
//   }

//     // isam.saveGraph(dyno::getOutputFilePath("test_bayes_tree.dot"));

//     std::function<void(const boost::shared_ptr<gtsam::ISAM2Clique>&)>
//     node_func = Node();
//     //
//     dyno::factor_graph_tools::travsersal::depthFirstTraversalEliminiationOrder(isam,
//     node_func); LOG(INFO) <<
//     dyno::container_to_string(dyno::factor_graph_tools::travsersal::getEliminatonOrder(isam));
//     // Data rootdata;
//     // Node preVisitor;
//     // no_op postVisitor;
//     // gtsam::treeTraversal::DepthFirstForest(isam, rootdata, preVisitor,
//     postVisitor);

// }

// //https://github.com/zhixy/SolveAXXB/blob/master/axxb/conventionalaxxbsvdsolver.cc
// TEST(CodeConcepts, sylvesterEquation) {
//     // Eigen::MatrixXd A;
//     // A.resize(4, 4);
//     // A << 1, 0, 2, 3,
//     //      4, 1, 0, 2,
//     //      0, 5, 5, 6,
//     //      1, 7, 9, 0;

//     gtsam::Pose3 L_k_1 =
//     dyno::utils::createRandomAroundIdentity<gtsam::Pose3>(0.1); gtsam::Pose3
//     L_k_1_H_k = dyno::utils::createRandomAroundIdentity<gtsam::Pose3>(0.03);

//     //L_k = L_K_1 * ^{L_k}_kH_{k-1}
//     gtsam::Pose3 L_k = L_k_1 * L_k_1_H_k ;
//     gtsam::Pose3 W_k_1_H_k = L_k_1 * L_k_1_H_k * L_k_1.inverse();

//     Eigen::MatrixXd A = W_k_1_H_k.matrix();
//     Eigen::MatrixXd B = L_k_1_H_k.matrix();

//     //1 as we only have one A here
//     Eigen::MatrixXd m = Eigen::MatrixXd::Zero(12*1,12);
//     Eigen::VectorXd b = Eigen::VectorXd::Zero(12*1);

//     Eigen::Matrix3d Ra = A.topLeftCorner(3,3);
//     Eigen::Vector3d Ta = A.topRightCorner(3,1);
//     Eigen::Matrix3d Rb = B.topLeftCorner(3,3);
//     Eigen::Vector3d Tb = B.topRightCorner(3,1);

//     m.block<9,9>(12*0,0) = Eigen::MatrixXd::Identity(9,9) -
//     Eigen::kroneckerProduct(Ra,Rb); m.block<3,9>(12*0+9,0) =
//     Eigen::kroneckerProduct(Eigen::MatrixXd::Identity(3,3),Tb.transpose());
//     m.block<3,3>(12*0+9,9) = Eigen::MatrixXd::Identity(3,3) - Ra;
//     b.block<3,1>(12*0+9,0) = Ta;

//     // //different to skew in gtsam...
//     // auto skew =[](const Eigen::Vector3d& u) {
//     //     Eigen::Matrix3d u_hat = Eigen::MatrixXd::Zero(3,3);
//     //     u_hat(0,1) = u(2);
//     //     u_hat(1,0) = -u(2);
//     //     u_hat(0,2) = -u(1);
//     //     u_hat(2,0) = u(1);
//     //     u_hat(1,2) = u(0);
//     //     u_hat(2,1) = -u(0);
//     //     return u_hat;
//     // };
//     // Eigen::Matrix3d Ta_skew = skew(Ta);
//     // // m.block<3,9>(12*0+9,0) =
//     Eigen::kroneckerProduct(Eigen::MatrixXd::Identity(3,3),Tb.transpose());
//     // // m.block<3,3>(12*0+9,9) = Eigen::MatrixXd::Identity(3,3) - Ra;
//     // // b.block<3,1>(12*0+9,0) = Ta;
//     // m.block<3,9>(12*0+9,0) =
//     Eigen::kroneckerProduct(Ta_skew,Tb.transpose());
//     // m.block<3,3>(12*0+9,9) = Ta_skew - Ta_skew*Ra;

//     // Eigen::JacobiSVD<Eigen::MatrixXd> svd( m, Eigen::ComputeFullV |
//     Eigen::ComputeFullU );
//     // CHECK(svd.computeV())<<"fail to compute V";

//     Eigen::Matrix<double, 12, 1> x = m.bdcSvd(Eigen::ComputeThinU |
//     Eigen::ComputeThinV).solve(b); Eigen::Matrix3d R = Eigen::Map<
//     Eigen::Matrix<double, 3, 3, Eigen::RowMajor> >(x.data()); //row major

//     LOG(INFO) << x;

//     Eigen::JacobiSVD<Eigen::MatrixXd> svd(R, Eigen::ComputeThinU |
//     Eigen::ComputeThinV); gtsam::Matrix44 handeyetransformation =
//     gtsam::Matrix44::Identity(); handeyetransformation.topLeftCorner(3,3) =
//     svd.matrixU() * svd.matrixV().transpose();
//     handeyetransformation.topRightCorner(3,1) = x.block<3,1>(9,0);

//     handeyetransformation.topRightCorner(3,1) = x.block<3,1>(9,0);

//     // Eigen::Matrix3d R_alpha;
//     // R_alpha.row(0) = svd.matrixV().block<3,1>(0,11).transpose();
//     // R_alpha.row(1) = svd.matrixV().block<3,1>(3,11).transpose();
//     // R_alpha.row(2) = svd.matrixV().block<3,1>(6,11).transpose();
//     // //double a = std::fabs(R_alpha.determinant());
//     // //double alpha =
//     R_alpha.determinant()/(pow(std::fabs(R_alpha.determinant()),4./3.));
//     // double det = R_alpha.determinant();
//     // double alpha = std::pow(std::abs(det),4./3.)/det;
//     // Eigen::HouseholderQR<Eigen::Matrix3d> qr(R_alpha/alpha);

//     // gtsam::Matrix44 handeyetransformation = gtsam::Matrix44::Identity();
//     // Eigen::Matrix3d Q = qr.householderQ();
//     // Eigen::Matrix3d Rwithscale = alpha*Q.transpose()*R_alpha;
//     // Eigen::Vector3d R_diagonal = Rwithscale.diagonal();
//     // for(int i=0;i<3;i++)
//     // {
//     //     handeyetransformation.block<3,1>(0,i) =
//     int(R_diagonal(i)>=0?1:-1)*Q.col(i);
//     // }

//     // handeyetransformation.topRightCorner(3,1) =
//     svd.matrixV().block<3,1>(9,11)/alpha;

//     // LOG(INFO) << A;
//     // // LOG(INFO) << B;
//     // LOG(INFO) << handeyetransformation;

//     // // gtsam::Matrix44 calc_C = A*handeyetransformation -
//     handeyetransformation * B; LOG(INFO) << L_k_1;

//      LOG(INFO) << A*handeyetransformation;
//     LOG(INFO) << handeyetransformation * B;

//     LOG(INFO) << handeyetransformation;

//     // Eigen::RealSchur<Eigen::MatrixXd> SchurA(A);
//     // Eigen::MatrixXd R = SchurA.matrixT();
//     // Eigen::MatrixXd U = SchurA.matrixU();

//     // // Eigen::MatrixXd B = -A.transpose();
//     // Eigen::MatrixXd B;
//     // B.resize(2, 2);
//     // B << 0, -1,
//     //      1, 0;

//     // Eigen::RealSchur<Eigen::MatrixXd> SchurB(B);
//     // Eigen::MatrixXd S = SchurB.matrixT();
//     // Eigen::MatrixXd V = SchurB.matrixU();

//     // //C
//     // // Eigen::MatrixXd I_33 =  gtsam::Matrix33::Zero();
//     // Eigen::MatrixXd C;
//     // C.resize(4, 2);
//     // C << 1, 0,
//     //      2, 0,
//     //      0, 3,
//     //      1, 1;

//     // Eigen::MatrixXd F = (U.adjoint() * C) * V;

//     // Eigen::MatrixXd Y =
//     Eigen::internal::matrix_function_solve_triangular_sylvester(R, S, F);

//     // Eigen::MatrixXd X = (U * Y) * V.adjoint();
//     // LOG(INFO) << "X= " << X;

//     // Eigen::MatrixXd C_calc = A * X + X * B;
//     // LOG(INFO) << "C calc= " << C_calc;

// }

TEST(CodeConcepts, drawInformationMatrix) {
  gtsam::Values initial_estimate;
  gtsam::NonlinearFactorGraph graph;
  const auto model = gtsam::noiseModel::Isotropic::Sigma(3, 1);

  using namespace gtsam::symbol_shorthand;

  // //smaller example
  // gtsam::Pose3 first_pose;
  // graph.emplace_shared<gtsam::NonlinearEquality<gtsam::Pose3> >(X(1),
  // gtsam::Pose3());

  // // create factor noise model with 3 sigmas of value 1
  // // const auto model = gtsam::noiseModel::Isotropic::Sigma(3, 1);
  // // create stereo camera calibration object with .2m between cameras
  // const gtsam::Cal3_S2Stereo::shared_ptr K(
  //     new gtsam::Cal3_S2Stereo(1000, 1000, 0, 320, 240, 0.2));

  // //create and add stereo factors between first pose (key value 1) and the
  // three landmarks
  // //
  // graph.emplace_shared<gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3>
  // >(gtsam::StereoPoint2(520, 480, 440), model, 1, 3, K);
  // //
  // graph.emplace_shared<gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3>
  // >(gtsam::StereoPoint2(120, 80, 440), model, 1, 4, K);
  // //
  // graph.emplace_shared<gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3>
  // >(gtsam::StereoPoint2(320, 280, 140), model, 1, 5, K);

  // // //create and add stereo factors between second pose and the three
  // landmarks
  // //
  // graph.emplace_shared<gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3>
  // >(gtsam::StereoPoint2(570, 520, 490), model, 2, 3, K);
  // //
  // graph.emplace_shared<gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3>
  // >(gtsam::StereoPoint2(70, 20, 490), model, 2, 4, K);
  //  graph.emplace_shared<gtsam::PoseToPointFactor<gtsam::Pose3,gtsam::Point3>
  //  >(X(1), L(1), gtsam::Point3(1, 1, 5), model);
  // graph.emplace_shared<gtsam::PoseToPointFactor<gtsam::Pose3,gtsam::Point3>
  // >(X(1), L(2),  gtsam::Point3(1, 1, 5), model);
  // graph.emplace_shared<gtsam::PoseToPointFactor<gtsam::Pose3,gtsam::Point3>
  // >(X(1), L(3), gtsam::Point3::Identity(), model);

  // //create and add stereo factors between second pose and the three landmarks
  // graph.emplace_shared<gtsam::PoseToPointFactor<gtsam::Pose3,gtsam::Point3>
  // >(X(2),L(1), gtsam::Point3::Identity(), model);
  // graph.emplace_shared<gtsam::PoseToPointFactor<gtsam::Pose3,gtsam::Point3>
  // >(X(2), L(2), gtsam::Point3::Identity(), model);
  // //
  // graph.emplace_shared<gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3>
  // >(gtsam::StereoPoint2(320, 270, 115), model, 2, 5, K);

  // // create Values object to contain initial estimates of camera poses and
  // // landmark locations

  // // create and add iniital estimates
  // initial_estimate.insert(X(1), first_pose);
  // initial_estimate.insert(X(2), gtsam::Pose3(gtsam::Rot3(),
  // gtsam::Point3(0.1, -0.1, 1.1))); initial_estimate.insert(L(1),
  // gtsam::Point3(1, 1, 5)); initial_estimate.insert(L(2), gtsam::Point3(-1, 1,
  // 5)); initial_estimate.insert(L(3), gtsam::Point3(1, -0.5, 5));

  // std::string calibration_loc =
  // gtsam::findExampleDataFile("VO_calibration.txt"); std::string pose_loc =
  // gtsam::findExampleDataFile("VO_camera_poses_large.txt"); std::string
  // factor_loc = gtsam::findExampleDataFile("VO_stereo_factors_large.txt");

  // // read camera calibration info from file
  // // focal lengths fx, fy, skew s, principal point u0, v0, baseline b
  // double fx, fy, s, u0, v0, b;
  // std::ifstream calibration_file(calibration_loc.c_str());
  // std::cout << "Reading calibration info" << std::endl;
  // calibration_file >> fx >> fy >> s >> u0 >> v0 >> b;

  // // create stereo camera calibration object
  // const gtsam::Cal3_S2Stereo::shared_ptr K(new gtsam::Cal3_S2Stereo(fx, fy,
  // s, u0, v0, b));

  // std::ifstream pose_file(pose_loc.c_str());
  // std::cout << "Reading camera poses" << std::endl;
  // int pose_id;
  // gtsam::MatrixRowMajor m(4, 4);
  // // read camera pose parameters and use to make initial estimates of camera
  // // poses
  // while (pose_file >> pose_id) {
  //     for (int i = 0; i < 16; i++) {
  //         pose_file >> m.data()[i];
  //     }
  //     initial_estimate.insert(gtsam::Symbol('x', pose_id), gtsam::Pose3(m));
  // }

  // // camera and landmark keys
  // size_t x, l;

  // // pixel coordinates uL, uR, v (same for left/right images due to
  // // rectification) landmark coordinates X, Y, Z in camera frame, resulting
  // from
  // // triangulation
  // double uL, uR, v, X, Y, Z;
  // std::ifstream factor_file(factor_loc.c_str());
  // std::cout << "Reading stereo factors" << std::endl;
  // // read stereo measurement details from file and use to create and add
  // // GenericStereoFactor objects to the graph representation
  // while (factor_file >> x >> l >> uL >> uR >> v >> X >> Y >> Z) {
  //     graph.emplace_shared<gtsam::GenericStereoFactor<gtsam::Pose3,
  //     gtsam::Point3> >(
  //         gtsam::StereoPoint2(uL, uR, v), model, gtsam::Symbol('x', x),
  //         gtsam::Symbol('l', l), K);
  //     // if the landmark variable included in this factor has not yet been
  //     added
  //     // to the initial variable value estimate, add it
  //     if (!initial_estimate.exists(gtsam::Symbol('l', l))) {
  // gtsam::Pose3 camPose = initial_estimate.at<gtsam::Pose3>(gtsam::Symbol('x',
  // x));
  //         // transformFrom() transforms the input Point3 from the camera pose
  //         space,
  //         // camPose, to the global space
  //         gtsam::Point3 worldPoint = camPose.transformFrom(gtsam::Point3(X,
  //         Y, Z)); initial_estimate.insert(gtsam::Symbol('l', l), worldPoint);
  //     }
  // }

  // auto gfg = graph.linearize(initial_estimate);
  // // gtsam::Matrix jacobian = gfg->jacobian().first;

  // gtsam::Ordering natural_ordering = gtsam::Ordering::Natural(*gfg);
  // gtsam::JacobianFactor jf(*gfg, natural_ordering);
  // gtsam::Matrix J = jf.jacobian().first;

  // {
  //     gtsam::Values pose_only_values;
  //     pose_only_values.insert(0, gtsam::Pose3::Identity());
  //     pose_only_values.insert(1, gtsam::Pose3::Identity());
  //     gtsam::NonlinearFactorGraph pose_only_graph;
  //     pose_only_graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(0,
  //     gtsam::Pose3::Identity(), gtsam::noiseModel::Isotropic::Sigma(6, 1));
  //     pose_only_graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(1,
  //     gtsam::Pose3::Identity(), gtsam::noiseModel::Isotropic::Sigma(6, 1));

  //     gtsam::Ordering natural_ordering_pose =
  //     gtsam::Ordering::Natural(pose_only_graph); auto gfg_pose =
  //     pose_only_graph.linearize(pose_only_values); gtsam::JacobianFactor
  //     jf_pose(*gfg_pose, natural_ordering_pose);

  //         // auto size = natural_ordering.size();
  //         // auto size1 = jf_pose.cols() * 6;
  //     //cols should be num variables * 6 as each pose has dimenstions
  //     variables EXPECT_EQ(natural_ordering_pose.size() *
  //     6,(jf_pose.getA().cols()));

  //     //this just a view HORIZONTALLY, vertically it is the entire matrix
  //     const gtsam::VerticalBlockMatrix::constBlock Ablock =
  //     jf_pose.getA(jf_pose.find(0));
  //     //in this example there should be 2? blocks
  //     // LOG(INFO) << "Num blocks " << Ablock.nBlocks();
  //     LOG(INFO) << Ablock;

  //     for(gtsam::Key key : natural_ordering_pose) {
  //     //this will have rows = J.rows(), cols = dimension of the variable
  //     const gtsam::VerticalBlockMatrix::constBlock Ablock =
  //     jf_pose.getA(jf_pose.find(key)); const size_t var_dimensions =
  //     Ablock.cols();cv::Vec3b(255, 0, 0); EXPECT_EQ(Ablock.rows(),
  //     jf_pose.rows());

  //     LOG(INFO) << "Start Col " << Ablock.startCol() << " Start row " <<
  //     Ablock.startRow() << " dims " << var_dimensions;
  //     //eachs start col shoudl be dim(key) apart
  //     // for (int i = 0; i < J.rows(); ++i) {
  //     //     for (int j = 0; j < J.cols(); ++j) {
  //     //         if (std::fabs(J(i, j)) > 1e-15) {
  //     //             // make non zero elements blue
  //     //             J_img.at<cv::Vec3b>(i, j) = cv::Vec3b(255, 0, 0);
  //     //         }
  //     //     }
  //     // }

  //     }

  // }

  // graph.saveGraph(dyno::getOutputFilePath("test_graph.dot"));

  // LOG(INFO) << natural_ordering.size();
  // LOG(INFO) << J.cols();

  // cv::Mat J_img(cv::Size(J.cols(), J.rows()), CV_8UC3, cv::Scalar(255, 255,
  // 255));

  // std::vector<std::pair<gtsam::Key, cv::Mat>> column_blocks;
  // LOG(INFO) << J_img.cols;
  // for(gtsam::Key key : natural_ordering) {
  //     //this will have rows = J.rows(), cols = dimension of the variable
  //     // LOG(INFO) << key;
  //     const gtsam::VerticalBlockMatrix::constBlock Ablock =
  //     jf.getA(jf.find(key)); const size_t var_dimensions = Ablock.cols();
  //     EXPECT_EQ(Ablock.rows(), J.rows());

  //     // LOG(INFO) << "Start Col " << Ablock.startCol() << " Start row " <<
  //     Ablock.startRow() << " dims " << var_dimensions;

  //     for (int i = 0; i < J.rows(); ++i) {
  //         for (int j = Ablock.startCol(); j < (Ablock.startCol() +
  //         var_dimensions); ++j) {
  //             ASSERT_LT(j, J_img.cols);
  //             ASSERT_LT(i, J_img.rows);
  //             if (std::fabs(J(i, j)) > 1e-15) {
  //                 // make non zero elements blue
  //                 const auto colour =
  //                 dyno::ColourMap::getObjectColour((int)var_dimensions);
  //                 J_img.at<cv::Vec3b>(i, j) =  cv::Vec3b(colour[0],
  //                 colour[1], colour[2]);
  //                 // J_img.at<cv::Vec3b>(i, j) = cv::Vec3b(255, 0, 0);
  //                 // J_img.at<cv::Vec3b>(i, j)[2] = colour[2];
  //             }
  //         }
  //     }

  //     cv::Mat b_img(cv::Size(var_dimensions, Ablock.rows()), CV_8UC3,
  //     cv::Scalar(255, 255, 255)); for (int i = 0; i < Ablock.rows(); ++i) {
  //         for (int j = 0; j < var_dimensions; ++j) {
  //             // ASSERT_LT(j, J_img.cols);
  //             // ASSERT_LT(i, J_img.rows);
  //             if (std::fabs(Ablock(i, j)) > 1e-15) {
  //                 // make non zero elements blue
  //                 const auto colour =
  //                 dyno::ColourMap::getObjectColour((int)var_dimensions);
  //                 b_img.at<cv::Vec3b>(i, j) =  cv::Vec3b(colour[0],
  //                 colour[1], colour[2]);
  //                 // J_img.at<cv::Vec3b>(i, j) = cv::Vec3b(255, 0, 0);
  //                 // J_img.at<cv::Vec3b>(i, j)[2] = colour[2];
  //             }
  //         }
  //     }

  //     column_blocks.push_back(std::make_pair(key, b_img));

  // }

  // LOG(INFO) << column_blocks.size();

  // cv::Size desired_size(480, 480);

  // const int current_cols = J.cols();
  // const int desired_cols = desired_size.width;
  // const int desired_rows = desired_size.height;

  // double ratio = (double)desired_cols/(double)current_cols;
  // LOG(INFO) << ratio;
  // cv::Mat concat_column_blocks;
  // // cv::Mat concat_column_blocks = column_blocks.at(0);
  // cv::Mat labels;

  // for(size_t i = 1; i < column_blocks.size(); i++) {
  //     gtsam::Key key = column_blocks.at(i).first;
  //     cv::Mat current_block = column_blocks.at(i).second;
  //     int scaled_cols = ratio * (int)current_block.cols;
  //     cv::resize(current_block, current_block, cv::Size(scaled_cols,
  //     desired_rows), 0, 0, cv::INTER_NEAREST);

  //     //draw text info
  //     int baseline=0;
  //     // cv::Size textSize =
  //     cv::getTextSize(gtsam::DefaultKeyFormatter(key),cv::FONT_HERSHEY_PLAIN,1,1,&baseline);

  //     const int text_box_height = 30;
  //     cv::Mat text_box(cv::Size(current_block.cols, text_box_height),
  //     CV_8UC3, cv::Scalar(255, 255, 255));

  //     constexpr static double kFontScale = 0.5;
  //     constexpr static int kFontFace = cv::FONT_HERSHEY_SIMPLEX;
  //     constexpr static int kThickness = 2;
  //     //draw text mid way in box
  //     cv::putText(text_box, gtsam::DefaultKeyFormatter(key),
  //     cv::Point(text_box.cols/2, text_box.rows/2), kFontFace, kFontScale,
  //     cv::Scalar(0, 0, 0), kThickness);

  //     // cv::imshow("text", text_box);
  //     // cv::waitKey(0);

  //     cv::vconcat(text_box, current_block, current_block);

  //     if(i == 1) {
  //         cv::Mat first_block = column_blocks.at(0).second;
  //         gtsam::Key key_0 = column_blocks.at(0).first;

  //         int first_scaled_cols = ratio * first_block.cols;
  //         cv::resize(first_block, first_block, cv::Size(first_scaled_cols,
  //         desired_rows), 0, 0, cv::INTER_NEAREST);

  //         //add text
  //         cv::Mat text_box_first(cv::Size(first_block.cols, text_box_height),
  //         CV_8UC3, cv::Scalar(255, 255, 255)); cv::putText(text_box,
  //         gtsam::DefaultKeyFormatter(key_0), cv::Point(text_box_first.cols/2,
  //         text_box_first.rows/2), kFontFace, kFontScale, cv::Scalar(0, 0, 0),
  //         kThickness);

  //         //concat text box on top of jacobian block
  //         cv::vconcat(text_box, first_block, first_block);
  //         //now concat with next jacobian block
  //         cv::hconcat(first_block, current_block, concat_column_blocks);

  //     }
  //     else {
  //         //concat current jacobian block with other blocks
  //         cv::hconcat(concat_column_blocks, current_block,
  //         concat_column_blocks);
  //     }

  //     //if not last add vertical line
  //     if(i < column_blocks.size() - 1) {
  //         cv::Mat vert_line(cv::Size(2, concat_column_blocks.rows), CV_8UC3,
  //         cv::Scalar(0, 0, 0));
  //         //concat blocks with vertial line
  //         cv::hconcat(concat_column_blocks, vert_line, concat_column_blocks);
  //         // concat_column_blocks =
  //         dyno::utils::concatenateImagesHorizontally(concat_column_blocks,
  //         vert_line);
  //     }

  //     // //all blocks should have the same number of rows
  //     // double scaled_cols =

  //     // //add vertical line between each variable block
  //     // cv::Mat vert_line(cv::Size(2, concat_column_blocks.rows), CV_8UC3,
  //     cv::Scalar(0, 0, 0));
  //     // concat_column_blocks =
  //     dyno::utils::concatenateImagesHorizontally(concat_column_blocks,
  //     vert_line);
  // }

  // dyno::NonlinearFactorGraphManager nlfg(graph, initial_estimate);

  // cv::Mat J_1 = nlfg.drawBlockJacobian(gtsam::Ordering::NATURAL,
  // dyno::factor_graph_tools::DrawBlockJacobiansOptions::makeDynoSamOptions());

  // for (int i = 0; i < J.rows(); ++i) {
  //     for (int j = 0; j < J.cols(); ++j) {
  //         if (std::fabs(J(i, j)) > 1e-15) {
  //             // make non zero elements blue
  //             J_img.at<cv::Vec3b>(i, j) = cv::Vec3b(255, 0, 0);
  //         }
  //     }
  // }

  // gtsam::Matrix I = jf.information();
  // cv::Mat I_img(cv::Size(I.rows(), I.cols()), CV_8UC3, cv::Scalar(255, 255,
  // 255)); for (int i = 0; i < I.rows(); ++i) {
  //     for (int j = 0; j < I.cols(); ++j) {
  //         if (std::fabs(I(i, j)) > 1e-15) {
  //             // make non zero elements blue
  //             I_img.at<cv::Vec3b>(i, j) = cv::Vec3b(255, 0, 0);
  //         }
  //     }
  // }
  // LOG(INFO) << dyno::to_string(concat_column_blocks.size());
  // //resize for viz
  // cv::resize(concat_column_blocks, concat_column_blocks, cv::Size(480, 480),
  // 0, 0, cv::INTER_NEAREST); cv::resize(J_img, J_img, cv::Size(480, 480), 0,
  // 0, cv::INTER_NEAREST);
  // // // cv::resize(I_img, I_img, cv::Size(480, 480), 0, 0, cv::INTER_CUBIC);

  // cv::imshow("Jacobian", concat_column_blocks);
  // cv::imshow("J orig", J_img);
  // cv::imshow("J_1", J_1);
  cv::waitKey(0);
}

TEST(CodeConcepts, testModifyOptionalString) {
  auto modify = [](std::optional<std::reference_wrapper<std::string>> string) {
    if (string) {
      string->get() = "udpated";
    }
  };

  std::string input = "before";
  modify(input);

  EXPECT_EQ(input, "udpated");
}

#include "dynosam_common/anms/NonMaximumSuppression.h"
#include "dynosam_common/anms/anms/anms.h"
#include "dynosam_processing/DataReaderUtils.hpp"
#include "internal/helpers.hpp"

TEST(CodeConcepts, dynamicObjectSampling) {
  using namespace dyno;
  const std::string mask_path = getTestDataPath() + "/kitti_04_mask_000014.txt";

  cv::Size size(1242, 375);
  cv::Mat mask;
  dyno::utils::loadSemanticMask(mask_path, size, mask);

  gtsam::FastMap<ObjectId, std::vector<cv::KeyPoint>> sampled_keypoints;
  for (int i = 0; i < mask.rows; i++) {
    for (int j = 0; j < mask.cols; j++) {
      const ObjectId object_id = mask.at<ObjectId>(i, j);

      if (object_id == background_label) {
        continue;
      }

      if (!sampled_keypoints.exists(object_id)) {
        sampled_keypoints.insert2(object_id, KeypointsCV{});
      }
      KeypointsCV& keypoints = sampled_keypoints.at(object_id);
      keypoints.push_back(utils::gtsamPointToKeyPoint(Keypoint(j, i)));
    }
  }
  cv::Mat mask_viz = dyno::ImageType::MotionMask::toRGB(mask);

  const int max_features_to_track = 50;
  static constexpr float tolerance = 0.001;
  Eigen::MatrixXd binning_mask;

  AdaptiveNonMaximumSuppression non_maximum_supression(
      AnmsAlgorithmType::RangeTree);
  for (auto& [object_id, opencv_keypoints] : sampled_keypoints) {
    // const int& number_tracked = object_tracking_info.num_track;
    const int number_tracked = opencv_keypoints.size();
    // int nr_corners_needed = std::max(
    //     max_features_to_track - number_tracked, 0);

    // std
    int nr_corners_needed = 100;

    std::vector<cv::KeyPoint>& max_keypoints = opencv_keypoints;
    // const size_t sampled_size = max_keypoints.size();
    max_keypoints = non_maximum_supression.suppressNonMax(
        opencv_keypoints, nr_corners_needed, tolerance, size.width, size.height,
        5, 5, binning_mask);

    LOG(INFO) << "Sampled " << number_tracked
              << " after anmns = " << max_keypoints.size();
    anms::VisualizeAll(mask_viz, max_keypoints,
                       "ANMS dynamic " + dyno::to_string(object_id));
  }
  // cv::waitKey(0);

  // cv::imshow("Mask", mask_viz);
  // cv::waitKey(0);
}
