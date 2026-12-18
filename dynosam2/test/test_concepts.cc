
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <gtsam/discrete/DiscreteFactorGraph.h>
#include <gtsam/discrete/DiscreteMarginals.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/inference/Symbol.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "dynosam_common/viz/Colour.hpp"

namespace {

struct PoseError {
  double translation;
  double rotation;
};

PoseError poseError(const gtsam::Pose3& reference,
                    const gtsam::Pose3& estimate) {
  const gtsam::Pose3 error = reference.between(estimate);

  return {error.translation().norm(),
          gtsam::Rot3::Logmap(error.rotation()).norm()};
}

gtsam::Pose3 makePose(double x, double y, double z, double roll, double pitch,
                      double yaw) {
  return gtsam::Pose3(gtsam::Rot3::RzRyRx(roll, pitch, yaw),
                      gtsam::Point3(x, y, z));
}

gtsam::Pose3 convertReferenceFrame(const gtsam::Pose3& L_W_A,
                                   const gtsam::Pose3& L_W_B,
                                   const gtsam::Pose3& L_W_k) {
  const gtsam::Pose3 H_W_B_k = L_W_k * L_W_B.inverse();
  const gtsam::Pose3 H_W_A_B = L_W_B * L_W_A.inverse();
  const gtsam::Pose3 H_W_A_k = H_W_B_k * H_W_A_B;

  return H_W_A_k * L_W_A;
}

void expectValidRotation(const gtsam::Pose3& pose, double tolerance) {
  const Eigen::Matrix3d R = pose.rotation().matrix();

  EXPECT_TRUE(R.allFinite());
  EXPECT_NEAR(R.determinant(), 1.0, tolerance);

  const Eigen::Matrix3d orthogonality_error =
      R.transpose() * R - Eigen::Matrix3d::Identity();

  EXPECT_LT(orthogonality_error.norm(), tolerance);
}

}  // namespace

TEST(PoseNumericalStability, ReferenceFrameConversionPreservesPose) {
  const gtsam::Pose3 L_W_A = makePose(1.2, -0.5, 2.0, 0.1, -0.2, 0.3);

  const gtsam::Pose3 L_W_B = makePose(3.0, 1.5, -0.7, -0.3, 0.15, 0.6);

  const gtsam::Pose3 L_W_k = makePose(-2.0, 4.0, 1.1, 0.2, 0.4, -0.5);

  const gtsam::Pose3 reconstructed = convertReferenceFrame(L_W_A, L_W_B, L_W_k);

  const PoseError error = poseError(L_W_k, reconstructed);

  EXPECT_LT(error.translation, 1e-10);
  EXPECT_LT(error.rotation, 1e-10);

  expectValidRotation(reconstructed, 1e-10);
}

TEST(PoseNumericalStability, RepeatedReferenceFrameConversionDoesNotDrift) {
  //   const gtsam::Pose3 L_W_A =
  //       makePose(1.2, -0.5, 2.0, 0.1, -0.2, 0.3);

  //   const gtsam::Pose3 L_W_B =
  //       makePose(3.0, 1.5, -0.7, -0.3, 0.15, 0.6);

  //   const gtsam::Pose3 original =
  //       makePose(-2.0, 4.0, 1.1, 0.2, 0.4, -0.5);
  const gtsam::Pose3 L_W_A =
      makePose(0.0012, -0.0005, 0.0020, 0.001, -0.002, 0.003);

  const gtsam::Pose3 L_W_B =
      makePose(-0.180, -0.020, -0.305, -0.003, 0.002, 0.001);

  const gtsam::Pose3 original =
      makePose(-0.2006, -0.0193, -0.3050, 0.001, -0.003, 0.002);

  gtsam::Pose3 current = original;

  constexpr size_t kMaxIterations = 100000;

  for (size_t i = 0; i < kMaxIterations; ++i) {
    current = convertReferenceFrame(L_W_A, L_W_B, current);

    if (!current.rotation().matrix().allFinite() ||
        !current.translation().allFinite()) {
      FAIL() << "Non-finite pose at iteration " << i;
    }
  }

  const PoseError error = poseError(original, current);

  EXPECT_LT(error.translation, 1e-8);
  EXPECT_LT(error.rotation, 1e-8);

  expectValidRotation(current, 1e-8);
}

TEST(PoseNumericalStability, CompositionWithInversePreservesIdentity) {
  const gtsam::Pose3 T = makePose(3.0, -2.0, 1.5, 0.4, -0.3, 0.8);

  gtsam::Pose3 result = gtsam::Pose3::Identity();

  constexpr size_t kMaxIterations = 100000;

  for (size_t i = 0; i < kMaxIterations; ++i) {
    result = result * T * T.inverse();

    if (!result.rotation().matrix().allFinite() ||
        !result.translation().allFinite()) {
      FAIL() << "Non-finite pose at iteration " << i;
    }
  }

  const PoseError error = poseError(gtsam::Pose3::Identity(), result);

  EXPECT_LT(error.translation, 1e-8);
  EXPECT_LT(error.rotation, 1e-8);

  expectValidRotation(result, 1e-8);
}

#include <gtest/gtest.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>

#include <Eigen/Core>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {

using Matrix3 = Eigen::Matrix3d;

struct RotationError {
  double orthogonality;
  double determinant_error;
  double max_element_error;
};

RotationError measureRotationError(const Matrix3& R) {
  const Matrix3 residual = R.transpose() * R - Matrix3::Identity();

  return {residual.norm(), std::abs(R.determinant() - 1.0),
          residual.cwiseAbs().maxCoeff()};
}

void printRotationError(const std::string& label, const Matrix3& R) {
  const RotationError error = measureRotationError(R);

  std::cout << std::scientific << std::setprecision(8) << label
            << " | orthogonality = " << error.orthogonality
            << " | determinant error = " << error.determinant_error
            << " | max element error = " << error.max_element_error << '\n';
}

TEST(RotationNumericalStability, RepeatedEigenMatrixComposition) {
  // Construct the initial rotations using GTSAM.
  const gtsam::Rot3 initial_rotation = gtsam::Rot3::RzRyRx(0.31, -0.27, 0.19);

  const gtsam::Rot3 increment_rotation =
      gtsam::Rot3::RzRyRx(0.0013, -0.0021, 0.0017);

  // Extract their matrices.
  Matrix3 R = initial_rotation.matrix();
  const Matrix3 dR = increment_rotation.matrix();

  std::cout << "\n=== Repeated Eigen matrix composition ===\n";

  printRotationError("Initial", R);
  printRotationError("Increment", dR);

  constexpr int kIterations = 1000000;

  for (int i = 1; i <= kIterations; ++i) {
    // Deliberately perform raw matrix multiplication.
    // No projection back onto SO(3) is performed.
    R = R * dR;

    if (i == 10 || i == 100 || i == 1000 || i == 10000 || i == 100000 ||
        i == kIterations) {
      printRotationError("Iteration " + std::to_string(i), R);
    }
  }

  const RotationError error = measureRotationError(R);

  // This is a diagnostic stress test, not a requirement that
  // every platform produce a particular amount of drift.
  EXPECT_TRUE(R.allFinite());
  EXPECT_TRUE(std::isfinite(error.orthogonality));
  EXPECT_TRUE(std::isfinite(error.determinant_error));

  std::cout << "Final orthogonality error: " << error.orthogonality << '\n';
}

TEST(RotationNumericalStability, RepeatedGtsamRot3Composition) {
  gtsam::Rot3 rotation = gtsam::Rot3::RzRyRx(0.31, -0.27, 0.19);

  const gtsam::Rot3 increment = gtsam::Rot3::RzRyRx(0.0013, -0.0021, 0.0017);

  std::cout << "\n=== Repeated GTSAM Rot3 composition ===\n";

  printRotationError("Initial", rotation.matrix());

  constexpr int kIterations = 1000000;

  for (int i = 1; i <= kIterations; ++i) {
    rotation = rotation.compose(increment);

    if (i == 10 || i == 100 || i == 1000 || i == 10000 || i == 100000 ||
        i == kIterations) {
      printRotationError("Iteration " + std::to_string(i), rotation.matrix());
    }
  }

  const Matrix3 R = rotation.matrix();
  const RotationError error = measureRotationError(R);

  EXPECT_TRUE(R.allFinite());
  EXPECT_TRUE(std::isfinite(error.orthogonality));
  EXPECT_TRUE(std::isfinite(error.determinant_error));

  std::cout << "Final orthogonality error: " << error.orthogonality << '\n';
}

TEST(RotationNumericalStability, RepeatedMatrixQuaternionConversions) {
  gtsam::Rot3 rotation = gtsam::Rot3::RzRyRx(0.31, -0.27, 0.19);

  std::cout << "\n=== Repeated matrix/quaternion conversions ===\n";

  printRotationError("Initial", rotation.matrix());

  constexpr int kIterations = 100000;

  for (int i = 1; i <= kIterations; ++i) {
    // Extract the matrix representation.
    const Matrix3 R = rotation.matrix();

    // Reconstruct Rot3 from the matrix.
    rotation = gtsam::Rot3(R);

    // Explicitly convert through a quaternion.
    const auto q = rotation.toQuaternion();

    rotation = gtsam::Rot3(q);

    if (i == 10 || i == 100 || i == 1000 || i == 10000 || i == kIterations) {
      printRotationError("Iteration " + std::to_string(i), rotation.matrix());
    }
  }

  const Matrix3 R = rotation.matrix();
  const RotationError error = measureRotationError(R);

  EXPECT_TRUE(R.allFinite());
  EXPECT_TRUE(std::isfinite(error.orthogonality));
  EXPECT_TRUE(std::isfinite(error.determinant_error));

  std::cout << "Final orthogonality error: " << error.orthogonality << '\n';
}

TEST(RotationNumericalStability, RepeatedCoordinateFrameConversions) {
  using gtsam::Point3;
  using gtsam::Pose3;
  using gtsam::Rot3;

  // Define fixed coordinate frames:
  // T_AB transforms coordinates from frame B to frame A.
  const Pose3 T_AB(Rot3::RzRyRx(0.03242431, -0.0022124417, 0.00012131419),
                   Point3(1.2, -0.7, 2.4));

  const Pose3 T_BC(Rot3::RzRyRx(-0.131313, 0.434346, 0.1545357637),
                   Point3(-0.4, 1.1, 0.8));

  const Pose3 T_CD(Rot3::RzRyRx(0.099998, -0.1121313136, 0.213153642629),
                   Point3(0.6, -0.3, 1.5));

  // Ground-truth transform between frames A and D.
  const Pose3 T_AD = T_AB.compose(T_BC).compose(T_CD);

  // Start with the ground-truth transform.
  Pose3 current = T_AD;

  std::cout << "\n=== Repeated coordinate frame conversions ===\n";

  printRotationError("Initial", current.rotation().matrix());

  constexpr int kIterations = 100000;

  for (int i = 1; i <= kIterations; ++i) {
    // A -> D -> A
    const Pose3 T_DA = current.inverse();

    // A -> D -> A -> D
    current = T_DA.inverse();

    // Introduce additional coordinate-frame conversions.
    // T_AB: B -> A
    // T_BC: C -> B
    // T_CD: D -> C
    //
    // T_AD = T_AB * T_BC * T_CD
    //
    // Recover the relative transforms using between().
    // const Pose3 recovered_T_BC =
    //     T_AB.between(T_AB.compose(T_BC));

    // const Pose3 recovered_T_CD =
    //     T_AB.compose(T_BC).between(T_AB.compose(T_BC).compose(T_CD));

    const Pose3 recovered_T_BC = T_AB.inverse() * T_AB * T_BC;
    // T_AB.between(T_AB.compose(T_BC));

    const Pose3 recovered_T_CD = (T_AB * T_BC).inverse() * (T_AB * T_BC * T_CD);
    // const Pose3 recovered_T_CD =
    // T_AB.compose(T_BC).between(T_AB.compose(T_BC).compose(T_CD));

    // Reconstruct the transform through the recovered frames.
    // current = T_AB.compose(recovered_T_BC).compose(recovered_T_CD);
    current = T_AB * recovered_T_BC * recovered_T_CD;

    if (i == 10 || i == 100 || i == 1000 || i == 10000 || i == kIterations) {
      printRotationError("Iteration " + std::to_string(i),
                         current.rotation().matrix());

      const Pose3 pose_error = T_AD.between(current);
      const gtsam::Vector6 error = Pose3::Logmap(pose_error);

      std::cout << "  Rotation deviation (rad): " << error.head<3>().norm()
                << "\n  Translation deviation (m): "
                << (current.translation() - T_AD.translation()).norm() << '\n';
    }
  }

  const Matrix3 R = current.rotation().matrix();
  const RotationError error = measureRotationError(R);

  EXPECT_TRUE(R.allFinite());
  EXPECT_TRUE(std::isfinite(error.orthogonality));
  EXPECT_TRUE(std::isfinite(error.determinant_error));

  std::cout << "Final orthogonality error: " << error.orthogonality << '\n';
}

TEST(RotationNumericalStability, RecursiveCoordinateFrameUpdates) {
  using gtsam::Point3;
  using gtsam::Pose3;
  using gtsam::Rot3;
  using gtsam::Vector6;

  // Initial world-frame poses.
  Pose3 T_WA(Rot3::RzRyRx(0.31, -0.27, 0.19), Point3(1.2, -0.7, 2.4));

  Pose3 T_WB(Rot3::RzRyRx(-0.13, 0.22, 0.17), Point3(-0.4, 1.1, 0.8));

  // Small relative motion applied at every iteration.
  const Pose3 delta_A(Rot3::RzRyRx(0.0013, -0.0021, 0.0017),
                      Point3(0.001, -0.002, 0.003));

  const Pose3 delta_B(Rot3::RzRyRx(-0.0011, 0.0018, 0.0023),
                      Point3(-0.002, 0.001, 0.001));

  // Reference states are propagated independently using the
  // same known increments.
  Pose3 reference_T_WA = T_WA;
  Pose3 reference_T_WB = T_WB;

  std::cout << "\n=== Recursive coordinate-frame updates ===\n";

  printRotationError("Initial T_WA", T_WA.rotation().matrix());
  printRotationError("Initial T_WB", T_WB.rotation().matrix());

  constexpr int kIterations = 100000;

  for (int i = 1; i <= kIterations; ++i) {
    // 1. Compute the relative pose using the current states.
    //
    // T_AB = T_WA^{-1} * T_WB
    const Pose3 T_AB = T_WA.between(T_WB);

    // 2. Update both poses.
    //
    // The update is deliberately expressed through composition.
    // The updated values become the inputs to the next iteration.
    T_WA = T_WA.compose(delta_A);
    T_WB = T_WB.compose(delta_B);

    // 3. Recompute the relative transform from the UPDATED states.
    const Pose3 updated_T_AB = T_WA.between(T_WB);

    // 4. Reconstruct T_WB from T_WA and the relative transform.
    //
    // This is an explicit coordinate-frame round trip.
    T_WB = T_WA.compose(updated_T_AB);

    // 5. Independently propagate the reference states.
    reference_T_WA = reference_T_WA.compose(delta_A);
    reference_T_WB = reference_T_WB.compose(delta_B);

    if (i == 10 || i == 100 || i == 1000 || i == 10000 || i == kIterations) {
      std::cout << "\nIteration " << i << '\n';

      printRotationError("T_WA", T_WA.rotation().matrix());
      printRotationError("T_WB", T_WB.rotation().matrix());
      printRotationError("T_AB", updated_T_AB.rotation().matrix());

      // Compare the recursively reconstructed pose against
      // the independently propagated reference.
      const Pose3 pose_error = reference_T_WB.between(T_WB);

      const Vector6 error = Pose3::Logmap(pose_error);

      std::cout << "Reference rotation deviation (rad): "
                << error.head<3>().norm() << '\n';

      std::cout << "Reference translation deviation (m): "
                << (T_WB.translation() - reference_T_WB.translation()).norm()
                << '\n';
    }
  }

  // Check that the resulting rotations remain finite.
  EXPECT_TRUE(T_WA.rotation().matrix().allFinite());
  EXPECT_TRUE(T_WB.rotation().matrix().allFinite());

  const RotationError error_A = measureRotationError(T_WA.rotation().matrix());

  const RotationError error_B = measureRotationError(T_WB.rotation().matrix());

  EXPECT_TRUE(std::isfinite(error_A.orthogonality));
  EXPECT_TRUE(std::isfinite(error_B.orthogonality));

  std::cout << "\nFinal T_WA orthogonality error: " << error_A.orthogonality
            << '\n';

  std::cout << "Final T_WB orthogonality error: " << error_B.orthogonality
            << '\n';
}

// void printRotationError(
//     const std::string& label,
//     const Matrix3& R) {
//   const RotationError error = measureRotationError(R);

//   std::cout << std::scientific << std::setprecision(8)
//             << label
//             << " | orthogonality = " << error.orthogonality
//             << " | determinant error = " << error.determinant_error
//             << " | max element error = " << error.max_element_error
//             << '\n';
// }

struct RecursiveResult {
  gtsam::Pose3 T_WA;
  gtsam::Pose3 T_WB;
};

RecursiveResult runRecursiveTest(bool useLieAlgebra) {
  using gtsam::Point3;
  using gtsam::Pose3;
  using gtsam::Rot3;

  Pose3 T_WA(Rot3::RzRyRx(0.31, -0.27, 0.19), Point3(1.2, -0.7, 2.4));

  Pose3 T_WB(Rot3::RzRyRx(-0.13, 0.22, 0.17), Point3(-0.4, 1.1, 0.8));

  const Pose3 delta_A(Rot3::RzRyRx(0.0013, -0.0021, 0.0017),
                      Point3(0.001, -0.002, 0.003));

  const Pose3 delta_B(Rot3::RzRyRx(-0.0011, 0.0018, 0.0023),
                      Point3(-0.002, 0.001, 0.001));

  std::cout << "\n=== "
            << (useLieAlgebra ? "Lie algebra reconstruction"
                              : "Direct composition reconstruction")
            << " ===\n";

  constexpr int kIterations = 100000;

  for (int i = 1; i <= kIterations; ++i) {
    // Propagate the two world poses.
    T_WA = T_WA.compose(delta_A);
    T_WB = T_WB.compose(delta_B);

    // Compute the relative pose using the current states.
    const Pose3 T_AB = T_WA.between(T_WB);

    if (useLieAlgebra) {
      // Map the relative pose to the Lie algebra se(3).
      const gtsam::Vector6 xi = Pose3::Logmap(T_AB);

      // Reconstruct the relative pose through the exponential map.
      const Pose3 T_AB_reconstructed = Pose3::Expmap(xi);

      // Feed the reconstructed relative pose back into the system.
      T_WB = T_WA.compose(T_AB_reconstructed);
    } else {
      // Directly feed the computed relative pose back into the system.
      T_WB = T_WA.compose(T_AB);
    }

    if (i == 10 || i == 100 || i == 1000 || i == 10000 || i == kIterations) {
      std::cout << "\nIteration " << i << '\n';

      printRotationError("T_WA", T_WA.rotation().matrix());
      printRotationError("T_WB", T_WB.rotation().matrix());
      printRotationError("T_AB", T_AB.rotation().matrix());
    }
  }

  const RotationError error_A = measureRotationError(T_WA.rotation().matrix());

  const RotationError error_B = measureRotationError(T_WB.rotation().matrix());

  EXPECT_TRUE(T_WA.rotation().matrix().allFinite());
  EXPECT_TRUE(T_WB.rotation().matrix().allFinite());

  EXPECT_TRUE(std::isfinite(error_A.orthogonality));
  EXPECT_TRUE(std::isfinite(error_B.orthogonality));

  std::cout << "\nFinal T_WA orthogonality error: " << error_A.orthogonality
            << '\n';

  std::cout << "Final T_WB orthogonality error: " << error_B.orthogonality
            << '\n';

  return {T_WA, T_WB};
}

TEST(RotationNumericalStability, CompareCompositionAndLieAlgebra) {
  const RecursiveResult composition_result = runRecursiveTest(false);

  const RecursiveResult lie_result = runRecursiveTest(true);

  const double composition_error =
      measureRotationError(composition_result.T_WB.rotation().matrix())
          .orthogonality;

  const double lie_error =
      measureRotationError(lie_result.T_WB.rotation().matrix()).orthogonality;

  std::cout << "\n=== Final comparison ===\n"
            << std::scientific << std::setprecision(8)
            << "Composition orthogonality error: " << composition_error << '\n'
            << "Lie algebra orthogonality error: " << lie_error << '\n';

  if (composition_error > 0.0) {
    std::cout << "Lie/composition error ratio: "
              << lie_error / composition_error << '\n';
  }

  // Both paths should produce finite, numerically usable rotations.
  EXPECT_TRUE(std::isfinite(composition_error));
  EXPECT_TRUE(std::isfinite(lie_error));
}

}  // namespace

// ---------------------------------------------------------------------------
// Concept: object-detection association as a discrete factor graph
// (prototype, 2026-12-18). Not used by dynosam2.
//
//   A* = argmax_A P(A, E | Z, X)
//
// conditioned on the predicted object states X (not estimated). Variables:
//   a_d in {object 0..J-1, NEW, CLUTTER}   one per detection d
//   e_j in {ABSENT, PRESENT}               one per object j (existence)
// Factors:
//   phi_d(a_d)                 detection likelihood: Gaussian on the box (and
//                              depth) residual to object j's prediction, gated;
//                              NEW / CLUTTER constants weighted by confidence
//   psi(a_d, a_d')             exclusion: two detections never take one object
//   pi_j and detection factor  over (e_j, a_d gated to j): prior P(e_j), a
//                              match needs e_j = PRESENT, a present object is
//                              detected with P_D (missed: 1 - P_D)
// ---------------------------------------------------------------------------
namespace association_concept {

using gtsam::DecisionTreeFactor;
using gtsam::DiscreteFactorGraph;
using gtsam::DiscreteKey;
using gtsam::DiscreteKeys;
using gtsam::DiscreteValues;

//! predicted state of object j in image k (from X)
struct PredictedObject {
  //! predicted box: centre u, v and width, height [px]
  gtsam::Vector4 box;
  //! predicted depth of the object centre [m]
  double depth;
  //! prior probability that the object is still present (pi_j)
  double p_exist;
  //! probability of detecting it if present (low when predicted occluded)
  double p_detect;
  //! time from the object's last estimate to this image [s]
  double prediction_horizon{1.0 / 15.0};
};

struct Detection {
  gtsam::Vector4 box;
  //! depth of the detection, e.g. median depth in its mask [m]
  double depth;
  double confidence;
};

struct Params {
  bool use_depth{true};
  bool use_existence{true};
  //! squared Mahalanobis distance beyond which a pair is not considered
  double gate_chi2{25.0};
  //! NEW / CLUTTER likelihood: as a match at this squared distance
  double birth_chi2{16.0};
  //! residual stds relative to the predicted size: box (of height), depth
  double sigma_box_rel{0.1};
  double sigma_depth_rel{0.1};

  // Calibrated likelihood (fitted on USYD-4D mpt_5p_5, 1748 matches where
  // ByteTrack and the graph agreed): Student-t per residual component
  // [du/w, dv/h, dw/w, dh/h, dz/z] with one-frame scales sigma_one_frame,
  // growing with the prediction horizon (box by g(h), depth by sqrt(g(h))).
  // Gate and birth at the 0.5th / 1st percentile of the agreed matches'
  // log-likelihood.
  bool calibrated{false};
  gtsam::Vector5 sigma_one_frame{
      (gtsam::Vector5() << 0.0416, 0.0108, 0.077, 0.0331, 0.0281).finished()};
  double depth_bias_rel{0.0135};
  double student_nu{4.0};
  double gate_loglik{-2.72};
  double birth_loglik{-1.42};
  //! depth term used when a depth is missing (median over agreed matches)
  double missing_depth_loglik{3.17};
};

// growth of the box residual scale with the prediction horizon h [s]: 1 for a
// one-frame prediction, then (0.011 + 0.289 sqrt(h)) / 0.0416 (fitted)
double horizonGrowth(double h) {
  if (h <= 0.07) return 1.0;
  return std::max(1.0, (0.011 + 0.289 * std::sqrt(h)) / 0.0416);
}

struct Result {
  //! per detection: object index, or kNew / kClutter
  std::vector<int> association;
  //! per object: present in the MAP
  std::vector<bool> present;
  //! per detection: marginal P(a_d) over {objects, NEW, CLUTTER}
  std::vector<gtsam::Vector> marginals;
};

constexpr int kNew = -1;
constexpr int kClutter = -2;

DiscreteKey associationKey(size_t d, size_t num_objects) {
  return {gtsam::Symbol('a', d), num_objects + 2};
}
DiscreteKey existenceKey(size_t j) { return {gtsam::Symbol('e', j), 2}; }

// A factor from a function of the keys' values; the table is enumerated with
// the last key varying fastest, checked against the factor itself.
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

  for (size_t i = 0; i < n; i++) {
    const std::vector<size_t> values = decode(i);
    DiscreteValues assignment;
    for (size_t m = 0; m < keys.size(); m++) {
      assignment[keys[m].first] = values[m];
    }
    CHECK(std::abs(factor(assignment) - table[i]) < 1e-12)
        << "Unexpected DecisionTreeFactor table ordering";
  }
  return factor;
}

// squared Mahalanobis distance of detection d to object j's prediction
double squaredDistance(const Detection& detection,
                       const PredictedObject& object, const Params& params) {
  const double sigma_box = params.sigma_box_rel * object.box(3);
  double chi2 =
      (detection.box - object.box).squaredNorm() / (sigma_box * sigma_box);
  // depth term only when both depths are known (NaN = unknown)
  if (params.use_depth && std::isfinite(detection.depth) &&
      std::isfinite(object.depth)) {
    const double sigma_depth = params.sigma_depth_rel * object.depth;
    const double r = detection.depth - object.depth;
    chi2 += r * r / (sigma_depth * sigma_depth);
  }
  return chi2;
}

// calibrated log-likelihood of detection d given object j's prediction
double calibratedLogLikelihood(const Detection& detection,
                               const PredictedObject& object,
                               const Params& params) {
  const double g = horizonGrowth(object.prediction_horizon);
  const gtsam::Vector4& z = detection.box;
  const gtsam::Vector4& b = object.box;
  const double residuals[4] = {(z(0) - b(0)) / b(2), (z(1) - b(1)) / b(3),
                               (z(2) - b(2)) / b(2), (z(3) - b(3)) / b(3)};
  const auto studentT = [&](double r, double sigma) {
    const double t = r / sigma;
    return -std::log(sigma) - 0.5 * (params.student_nu + 1.0) *
                                  std::log(1.0 + t * t / params.student_nu);
  };
  double loglik = 0.0;
  for (int i = 0; i < 4; i++) {
    loglik += studentT(residuals[i], params.sigma_one_frame(i) * g);
  }
  if (params.use_depth && std::isfinite(detection.depth) &&
      std::isfinite(object.depth)) {
    const double r =
        (detection.depth - object.depth) / object.depth - params.depth_bias_rel;
    loglik += studentT(r, params.sigma_one_frame(4) * std::sqrt(g));
  } else if (params.use_depth) {
    loglik += params.missing_depth_loglik;
  }
  return loglik;
}

Result associate(const std::vector<PredictedObject>& objects,
                 const std::vector<Detection>& detections, const Params& params,
                 bool compute_marginals = false) {
  const size_t J = objects.size();
  const size_t D = detections.size();
  const size_t kNewValue = J, kClutterValue = J + 1;

  // gating: which detections may take which object
  std::vector<std::vector<bool>> gated(D, std::vector<bool>(J, false));
  std::vector<std::vector<double>> chi2(D, std::vector<double>(J, 0.0));
  for (size_t d = 0; d < D; d++) {
    for (size_t j = 0; j < J; j++) {
      if (params.calibrated) {
        // stored as -2 log-likelihood so that phi = exp(-0.5 chi2) below
        const double loglik =
            calibratedLogLikelihood(detections[d], objects[j], params);
        chi2[d][j] = -2.0 * loglik;
        gated[d][j] = loglik >= params.gate_loglik;
      } else {
        chi2[d][j] = squaredDistance(detections[d], objects[j], params);
        gated[d][j] = chi2[d][j] < params.gate_chi2;
      }
    }
  }

  DiscreteFactorGraph graph;

  // phi_d: detection likelihood
  for (size_t d = 0; d < D; d++) {
    const double c = detections[d].confidence;
    const double birth = params.calibrated ? std::exp(params.birth_loglik)
                                           : std::exp(-0.5 * params.birth_chi2);
    graph.push_back(
        makeFactor({associationKey(d, J)}, [&](const std::vector<size_t>& v) {
          const size_t a = v[0];
          if (a == kNewValue) return c * birth;
          if (a == kClutterValue) return (1.0 - c) * birth;
          return gated[d][a] ? c * std::exp(-0.5 * chi2[d][a]) : 0.0;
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

  // existence: prior, match needs PRESENT, detected with P_D
  if (params.use_existence) {
    for (size_t j = 0; j < J; j++) {
      DiscreteKeys keys{existenceKey(j)};
      for (size_t d = 0; d < D; d++) {
        if (gated[d][j]) keys.push_back(associationKey(d, J));
      }
      const PredictedObject& object = objects[j];
      graph.push_back(makeFactor(keys, [&](const std::vector<size_t>& v) {
        const bool present = v[0] == 1;
        bool matched = false;
        for (size_t m = 1; m < v.size(); m++) matched |= v[m] == j;
        if (!present) return matched ? 0.0 : 1.0 - object.p_exist;
        return object.p_exist *
               (matched ? object.p_detect : 1.0 - object.p_detect);
      }));
    }
  }

  // MAP
  const DiscreteValues map = graph.optimize();
  Result result;
  for (size_t d = 0; d < D; d++) {
    const size_t a = map.at(associationKey(d, J).first);
    result.association.push_back(a == kNewValue       ? kNew
                                 : a == kClutterValue ? kClutter
                                                      : static_cast<int>(a));
  }
  for (size_t j = 0; j < J; j++) {
    result.present.push_back(!params.use_existence ||
                             map.at(existenceKey(j).first) == 1);
  }

  if (compute_marginals) {
    const gtsam::DiscreteMarginals marginals(graph);
    for (size_t d = 0; d < D; d++) {
      result.marginals.push_back(
          marginals.marginalProbabilities(associationKey(d, J)));
    }
  }
  return result;
}

Detection detectionAt(double u, double v, double depth,
                      double confidence = 0.9) {
  return {gtsam::Vector4(u, v, 60, 150), depth, confidence};
}
PredictedObject objectAt(double u, double v, double depth,
                         double p_detect = 0.9, double p_exist = 0.9) {
  return {gtsam::Vector4(u, v, 60, 150), depth, p_exist, p_detect};
}

// Two people overlapping in the image at 3 m and 6 m: each detection's box is
// closer to the other person's prediction. Boxes alone swap them; depth does
// not.
TEST(AssociationConcept, CrossingResolvedByDepth) {
  const std::vector<PredictedObject> objects{objectAt(300, 200, 3.0),
                                             objectAt(310, 205, 6.0)};
  const std::vector<Detection> detections{detectionAt(312, 203, 3.1),
                                          detectionAt(298, 199, 5.8)};

  Params box_only;
  box_only.use_depth = false;
  EXPECT_EQ(associate(objects, detections, box_only).association,
            (std::vector<int>{1, 0}));

  const Result result = associate(objects, detections, Params{}, true);
  EXPECT_EQ(result.association, (std::vector<int>{0, 1}));
  LOG(INFO) << "Crossing marginals P(a_0) [obj0, obj1, new, clutter]: "
            << result.marginals[0].transpose();
}

// Object 1 is not detected. Predicted occluded (low P_D): it stays present.
// Predicted visible (high P_D): the miss means it is gone.
TEST(AssociationConcept, MissedObjectOccludedOrGone) {
  const std::vector<Detection> detections{detectionAt(300, 200, 3.0)};

  const std::vector<PredictedObject> occluded{
      objectAt(300, 200, 3.0), objectAt(320, 210, 6.0, /*p_detect=*/0.1)};
  const Result kept = associate(occluded, detections, Params{});
  EXPECT_EQ(kept.association, (std::vector<int>{0}));
  EXPECT_EQ(kept.present, (std::vector<bool>{true, true}));

  const std::vector<PredictedObject> visible{
      objectAt(300, 200, 3.0), objectAt(320, 210, 6.0, /*p_detect=*/0.95)};
  const Result gone = associate(visible, detections, Params{});
  EXPECT_EQ(gone.association, (std::vector<int>{0}));
  EXPECT_EQ(gone.present, (std::vector<bool>{true, false}));
}

// A detection far from every object: confident -> new object, not confident
// -> clutter.
TEST(AssociationConcept, BirthAndClutter) {
  const std::vector<PredictedObject> objects{objectAt(300, 200, 3.0)};
  const std::vector<Detection> detections{detectionAt(300, 200, 3.0),
                                          detectionAt(550, 100, 4.0, 0.9),
                                          detectionAt(100, 300, 5.0, 0.2)};
  const Result result = associate(objects, detections, Params{});
  EXPECT_EQ(result.association, (std::vector<int>{0, kNew, kClutter}));
}

// Without existence variables the MAP is the best joint assignment with
// exclusion (what the Hungarian step of ByteTrack solves), checked by
// enumerating every assignment.
TEST(AssociationConcept, MapEqualsBestJointAssignment) {
  const std::vector<PredictedObject> objects{objectAt(300, 200, 3.0),
                                             objectAt(315, 205, 3.5),
                                             objectAt(330, 195, 4.0)};
  const std::vector<Detection> detections{detectionAt(310, 202, 3.4),
                                          detectionAt(325, 198, 3.8, 0.6),
                                          detectionAt(303, 201, 3.1)};
  Params params;
  params.use_existence = false;
  const Result result = associate(objects, detections, params);

  // enumerate a_d in {0..J-1, NEW, CLUTTER}
  const size_t J = objects.size(), V = J + 2;
  const double birth = std::exp(-0.5 * params.birth_chi2);
  double best = -1.0;
  std::vector<int> best_assignment;
  for (size_t i = 0; i < V * V * V; i++) {
    const std::vector<size_t> a{i / (V * V), (i / V) % V, i % V};
    double p = 1.0;
    for (size_t d = 0; d < 3; d++) {
      const double c = detections[d].confidence;
      if (a[d] == J) {
        p *= c * birth;
      } else if (a[d] == J + 1) {
        p *= (1.0 - c) * birth;
      } else {
        const double chi2 =
            squaredDistance(detections[d], objects[a[d]], params);
        p *= chi2 < params.gate_chi2 ? c * std::exp(-0.5 * chi2) : 0.0;
        for (size_t d2 = 0; d2 < d; d2++) p *= (a[d2] == a[d]) ? 0.0 : 1.0;
      }
    }
    if (p > best) {
      best = p;
      best_assignment.clear();
      for (size_t d = 0; d < 3; d++) {
        best_assignment.push_back(a[d] == J       ? kNew
                                  : a[d] == J + 1 ? kClutter
                                                  : static_cast<int>(a[d]));
      }
    }
  }
  EXPECT_EQ(result.association, best_assignment);
  LOG(INFO) << "Best joint assignment: " << best_assignment[0] << " "
            << best_assignment[1] << " " << best_assignment[2];
}

// ---------------------------------------------------------------------------
// Offline replay of the association concept on a byte3d tracker debug dump
// (--tracker_debug_output). Per frame, the factor graph associates the
// detections with the prior objects; its choices are compared with ByteTrack's
// in that run. Open loop: the objects and their ids each frame come from the
// run (ByteTrack's decisions), so this compares single-frame decisions only.
//
//   dynosam2_test --gtest_filter=AssociationConcept.Replay*
//     --association_replay_run=/root/results/claude_runs/<run>
//     --association_replay_dataset=/root/data/usyd_4d/processed/<sequence>
// Writes <run>/tracker_debug/association_replay.csv.
// ---------------------------------------------------------------------------

using Row = std::map<std::string, std::string>;

std::vector<Row> readCsv(const std::filesystem::path& path) {
  std::ifstream file(path);
  CHECK(file.good()) << "Cannot read " << path;
  const auto split = [](const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream ss(line);
    for (std::string field; std::getline(ss, field, ',');) {
      fields.push_back(field);
    }
    if (!line.empty() && line.back() == ',') fields.emplace_back();
    return fields;
  };
  std::string line;
  std::getline(file, line);
  const std::vector<std::string> header = split(line);
  std::vector<Row> rows;
  while (std::getline(file, line)) {
    const std::vector<std::string> fields = split(line);
    Row row;
    for (size_t i = 0; i < header.size() && i < fields.size(); i++) {
      row[header[i]] = fields[i];
    }
    rows.push_back(row);
  }
  return rows;
}

// x, y, w, h fields with a prefix -> centre box, or nothing if empty
std::optional<gtsam::Vector4> centreBox(const Row& row,
                                        const std::string& prefix) {
  const std::string& x = row.at(prefix + "x");
  if (x.empty()) return std::nullopt;
  const double w = std::stod(row.at(prefix + "w"));
  const double h = std::stod(row.at(prefix + "h"));
  return gtsam::Vector4(std::stod(x) + 0.5 * w,
                        std::stod(row.at(prefix + "y")) + 0.5 * h, w, h);
}

struct ReplayFrame {
  //! image stamp [ns] as in the dataset file names
  std::string stamp;
  std::vector<PredictedObject> objects;
  std::vector<int> object_ids;
  std::vector<Detection> detections;
  //! ByteTrack's choice per detection: track id, kNew (new track) or
  //! kClutter (not used)
  std::vector<int> bytetrack;
};

// box fields of a tracker_debug.csv / detections.csv row as integers
std::array<int, 4> intBox(const Row& row, const std::string& prefix) {
  return {static_cast<int>(std::lround(std::stod(row.at(prefix + "x")))),
          static_cast<int>(std::lround(std::stod(row.at(prefix + "y")))),
          static_cast<int>(std::lround(std::stod(row.at(prefix + "w")))),
          static_cast<int>(std::lround(std::stod(row.at(prefix + "h"))))};
}

// fraction of centre box a covered by centre box b
double coveredFraction(const gtsam::Vector4& a, const gtsam::Vector4& b) {
  const double iw =
      std::max(0.0, std::min(a(0) + a(2) / 2, b(0) + b(2) / 2) -
                        std::max(a(0) - a(2) / 2, b(0) - b(2) / 2));
  const double ih =
      std::max(0.0, std::min(a(1) + a(3) / 2, b(1) + b(3) / 2) -
                        std::max(a(1) - a(3) / 2, b(1) - b(3) / 2));
  return iw * ih / (a(2) * a(3));
}

std::map<size_t, ReplayFrame> loadReplay(const std::filesystem::path& run,
                                         const std::filesystem::path& dataset,
                                         double frame_rate) {
  const std::filesystem::path debug = run / "tracker_debug";
  std::map<size_t, ReplayFrame> frames;

  // image stamps by frame (frame 0 has no prior stamp in the dump)
  std::map<size_t, std::string> stamps;
  for (const Row& r : readCsv(run / "dynosam2_tracking_camera_pose_log.csv")) {
    stamps[std::stoul(r.at("frame_id"))] = r.at("timestamp");
  }

  // prior objects: predicted box (else Kalman box), depth, existence prior
  for (const Row& r : readCsv(debug / "objects.csv")) {
    std::optional<gtsam::Vector4> box = centreBox(r, "predicted_");
    if (!box) box = centreBox(r, "kalman_");
    if (!box) continue;
    const double horizon = std::stod(r.at("prediction_horizon"));
    PredictedObject object;
    object.box = *box;
    object.depth = r.at("predicted_depth").empty()
                       ? std::numeric_limits<double>::quiet_NaN()
                       : std::stod(r.at("predicted_depth"));
    // survival 0.98 per frame since the last estimate
    object.p_exist = std::pow(0.98, std::max(0.0, horizon * frame_rate - 1));
    object.p_detect = 0.9;
    object.prediction_horizon = horizon;
    const size_t f = std::stoul(r.at("frame_id"));
    ReplayFrame& frame = frames[f];
    if (stamps.count(f)) frame.stamp = stamps[f];
    frame.objects.push_back(object);
    frame.object_ids.push_back(std::stoi(r.at("object_id")));
  }

  // occlusion: lower P_D if a nearer object's box covers most of this one
  for (auto& [f, frame] : frames) {
    for (size_t j = 0; j < frame.objects.size(); j++) {
      for (size_t i = 0; i < frame.objects.size(); i++) {
        const PredictedObject& a = frame.objects[j];
        const PredictedObject& b = frame.objects[i];
        if (i != j && b.depth < a.depth &&
            coveredFraction(a.box, b.box) > 0.5) {
          frame.objects[j].p_detect = 0.3;
        }
      }
    }
  }

  // detections with depth: median of the depth image [mm] inside the mask
  std::map<std::pair<size_t, std::array<int, 4>>, size_t> detection_index;
  std::map<size_t, cv::Mat> masks, depths;
  for (const Row& r : readCsv(debug / "detections.csv")) {
    const size_t f = std::stoul(r.at("frame_id"));
    if (!frames.count(f) || !stamps.count(f)) continue;
    ReplayFrame& frame = frames[f];
    const size_t d = std::stoul(r.at("detection_index"));
    const std::array<int, 4> b = intBox(r, "");
    Detection detection;
    detection.box =
        gtsam::Vector4(b[0] + 0.5 * b[2], b[1] + 0.5 * b[3], b[2], b[3]);
    detection.confidence = std::stod(r.at("confidence"));
    detection.depth = std::numeric_limits<double>::quiet_NaN();

    if (!masks.count(f)) {
      std::ostringstream mask_name;
      mask_name << "frame_" << std::setw(6) << std::setfill('0') << f << ".png";
      masks[f] = cv::imread((debug / "masks" / mask_name.str()).string(),
                            cv::IMREAD_UNCHANGED);
      depths[f] =
          cv::imread((dataset / "depth" / (stamps[f] + ".png")).string(),
                     cv::IMREAD_UNCHANGED);
    }
    const cv::Mat& mask = masks[f];
    const cv::Mat& depth = depths[f];
    if (!mask.empty() && !depth.empty()) {
      std::vector<double> values;
      for (int v = 0; v < mask.rows; v++) {
        for (int u = 0; u < mask.cols; u++) {
          const uint16_t z = depth.at<uint16_t>(v, u);
          if (mask.at<uint16_t>(v, u) == d + 1 && z > 0) values.push_back(z);
        }
      }
      if (values.size() >= 20) {
        std::nth_element(values.begin(), values.begin() + values.size() / 2,
                         values.end());
        detection.depth = values[values.size() / 2] / 1000.0;
      }
    }
    CHECK_EQ(frame.detections.size(), d);
    frame.detections.push_back(detection);
    frame.bytetrack.push_back(kClutter);
    detection_index[{f, b}] = d;
  }

  // ByteTrack's choice for each detection it used
  for (const Row& r : readCsv(debug / "tracker_debug.csv")) {
    if (r.at("detection_x").empty()) continue;
    const size_t f = std::stoul(r.at("frame_id"));
    const auto it = detection_index.find({f, intBox(r, "detection_")});
    if (it == detection_index.end()) continue;
    frames[f].bytetrack[it->second] =
        r.at("outcome") == "new" ? kNew : std::stoi(r.at("track_id"));
  }
  return frames;
}

}  // namespace association_concept

DEFINE_string(association_replay_run, "",
              "Run folder with tracker_debug/ from a byte3d run "
              "(--tracker_debug_output)");
DEFINE_string(association_replay_dataset, "",
              "Dataset folder with depth/<stamp_ns>.png (USYD-4D export)");
DEFINE_double(association_replay_frame_rate, 15.0, "Image rate [Hz]");
DEFINE_bool(association_replay_calibrated, true,
            "Use the calibrated (Student-t, horizon-dependent) likelihood");

namespace association_concept {

TEST(AssociationConcept, ReplayOnTrackerDump) {
  if (FLAGS_association_replay_run.empty() ||
      FLAGS_association_replay_dataset.empty()) {
    GTEST_SKIP() << "Set --association_replay_run and "
                    "--association_replay_dataset";
  }
  const std::filesystem::path run(FLAGS_association_replay_run);
  const std::map<size_t, ReplayFrame> frames =
      loadReplay(run, FLAGS_association_replay_dataset,
                 FLAGS_association_replay_frame_rate);

  std::ofstream out(run / "tracker_debug" / "association_replay.csv");
  out << "frame_id,detection_index,confidence,detection_depth,bytetrack,"
         "factor_graph,class,p_factor_graph,p_bytetrack_choice\n";

  // disagreement images: the run's debug image with both choices drawn
  const std::filesystem::path image_folder =
      run / "tracker_debug" / "replay_disagreements";
  std::filesystem::create_directories(image_folder);
  const std::filesystem::path side_by_side_folder =
      run / "tracker_debug" / "replay_side_by_side";
  std::filesystem::create_directories(side_by_side_folder);
  cv::VideoWriter video;
  const auto toRect = [](const gtsam::Vector4& b) {
    return cv::Rect(static_cast<int>(b(0) - b(2) / 2),
                    static_cast<int>(b(1) - b(3) / 2), static_cast<int>(b(2)),
                    static_cast<int>(b(3)));
  };
  const auto idText = [](int id) {
    return id == kNew       ? std::string("new")
           : id == kClutter ? std::string("none")
                            : std::to_string(id);
  };

  // comparison classes, per detection
  std::map<std::string, size_t> counts;
  for (const auto& [f, frame] : frames) {
    if (frame.detections.empty()) continue;
    Params params;
    params.calibrated = FLAGS_association_replay_calibrated;
    const Result result =
        associate(frame.objects, frame.detections, params, true);
    const size_t J = frame.objects.size();
    cv::Mat image;

    for (size_t d = 0; d < frame.detections.size(); d++) {
      // factor graph choice as an object id
      const int a = result.association[d];
      const int fg = a >= 0 ? frame.object_ids[a] : a;
      const int bt = frame.bytetrack[d];
      const bool bt_prior_object =
          bt >= 0 && std::find(frame.object_ids.begin(), frame.object_ids.end(),
                               bt) != frame.object_ids.end();

      std::string cls;
      if (fg == bt) {
        cls = "agree";
      } else if (bt >= 0 && !bt_prior_object) {
        cls = "bytetrack_track_without_prior";
      } else if (bt_prior_object && fg >= 0) {
        cls = "different_object";
      } else if (bt_prior_object) {
        cls = "bytetrack_object_graph_new_or_clutter";
      } else if (fg >= 0) {
        cls = bt == kNew ? "bytetrack_new_track_graph_object"
                         : "bytetrack_unused_graph_object";
      } else {
        cls = "both_not_prior_object";
      }
      counts[cls]++;

      // marginal of the graph's choice and of ByteTrack's (if a prior object)
      const gtsam::Vector& m = result.marginals[d];
      const double p_fg = m(a >= 0 ? a : (a == kNew ? J : J + 1));
      double p_bt = -1.0;
      for (size_t j = 0; j < J; j++) {
        if (frame.object_ids[j] == bt) p_bt = m(j);
      }
      out << f << "," << d << "," << frame.detections[d].confidence << ","
          << frame.detections[d].depth << "," << bt << "," << fg << "," << cls
          << "," << p_fg << "," << p_bt << "\n";

      // draw a disagreement the graph could have decided (not tracks
      // without a prior, which the graph does not see)
      if (cls == "agree" || cls == "bytetrack_track_without_prior" ||
          cls == "both_not_prior_object") {
        continue;
      }
      if (image.empty()) {
        std::ostringstream name;
        name << "frame_" << std::setw(6) << std::setfill('0') << f << ".png";
        image = cv::imread((run / "tracker_debug" / name.str()).string());
        if (image.empty()) continue;
        // darken the run's drawing so the replay overlay stands out
        image = 0.5 * image;
      }
      const cv::Scalar red(0, 0, 255), green(0, 255, 0), yellow(0, 255, 255);
      // predicted boxes of the two chosen objects
      for (size_t j = 0; j < J; j++) {
        const int id = frame.object_ids[j];
        if (id == bt) {
          cv::rectangle(image, toRect(frame.objects[j].box), red, 1);
          cv::putText(image, "pred " + std::to_string(id),
                      toRect(frame.objects[j].box).br() + cv::Point(-50, 12),
                      cv::FONT_HERSHEY_SIMPLEX, 0.4, red, 1);
        }
        if (id == fg) {
          cv::rectangle(image, toRect(frame.objects[j].box), green, 1);
          cv::putText(image, "pred " + std::to_string(id),
                      toRect(frame.objects[j].box).br() + cv::Point(-50, 24),
                      cv::FONT_HERSHEY_SIMPLEX, 0.4, green, 1);
        }
      }
      // the detection with both choices
      const cv::Rect box = toRect(frame.detections[d].box);
      cv::rectangle(image, box, yellow, 2);
      std::ostringstream label;
      label << "det " << d << " (" << std::setprecision(2)
            << frame.detections[d].depth << " m)";
      cv::putText(image, label.str(), box.tl() + cv::Point(0, -30),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, yellow, 1);
      std::ostringstream bt_label, fg_label;
      bt_label << "ByteTrack: " << idText(bt);
      if (p_bt >= 0) bt_label << " (p " << std::setprecision(2) << p_bt << ")";
      fg_label << "graph: " << idText(fg) << " (p " << std::setprecision(2)
               << p_fg << ")";
      cv::putText(image, bt_label.str(), box.tl() + cv::Point(0, -17),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, red, 1);
      cv::putText(image, fg_label.str(), box.tl() + cv::Point(0, -4),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, green, 1);
    }
    if (!image.empty()) {
      std::ostringstream name;
      name << "frame_" << std::setw(6) << std::setfill('0') << f << ".png";
      cv::imwrite((image_folder / name.str()).string(), image);
    }

    // every frame side by side: the run (ByteTrack) | the graph's association
    std::ostringstream name;
    name << "frame_" << std::setw(6) << std::setfill('0') << f << ".png";
    const cv::Mat run_image =
        cv::imread((run / "tracker_debug" / name.str()).string());
    cv::Mat graph_image =
        cv::imread((FLAGS_association_replay_dataset /
                    std::filesystem::path("rgb") / (frame.stamp + ".png"))
                       .string());
    if (run_image.empty() || graph_image.empty()) continue;
    const auto colour = [](int id) {
      return dyno::Color::uniqueId(static_cast<size_t>(id)).bgra();
    };
    // predicted boxes of every prior object (thin, object colour)
    for (size_t j = 0; j < J; j++) {
      const int id = frame.object_ids[j];
      cv::rectangle(graph_image, toRect(frame.objects[j].box), colour(id), 1);
      std::ostringstream label;
      label << "pred " << id << " " << std::setprecision(2)
            << frame.objects[j].depth << "m";
      cv::putText(graph_image, label.str(),
                  toRect(frame.objects[j].box).br() + cv::Point(-70, 12),
                  cv::FONT_HERSHEY_SIMPLEX, 0.35, colour(id), 1);
    }
    // detections (thick): graph's object id and probability; ByteTrack's id
    // in red where it differs
    for (size_t d = 0; d < frame.detections.size(); d++) {
      const int a = result.association[d];
      const int fg = a >= 0 ? frame.object_ids[a] : a;
      const int bt = frame.bytetrack[d];
      const double p_fg =
          result.marginals[d](a >= 0 ? a : (a == kNew ? J : J + 1));
      const cv::Rect box = toRect(frame.detections[d].box);
      const cv::Scalar c = fg >= 0 ? colour(fg) : cv::Scalar(255, 255, 255);
      cv::rectangle(graph_image, box, c, fg >= 0 ? 2 : 1);
      std::ostringstream label;
      label << idText(fg) << " (p " << std::setprecision(2) << p_fg << ")";
      cv::putText(graph_image, label.str(), box.tl() + cv::Point(0, -4),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, c, 1);
      if (bt != fg) {
        cv::putText(graph_image, "ByteTrack: " + idText(bt),
                    box.tl() + cv::Point(0, -17), cv::FONT_HERSHEY_SIMPLEX,
                    0.45, cv::Scalar(0, 0, 255), 1);
      }
    }
    cv::putText(graph_image, "factor graph, frame " + std::to_string(f),
                cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(255, 255, 255), 1);
    cv::Mat side_by_side;
    cv::hconcat(run_image, graph_image, side_by_side);
    cv::imwrite((side_by_side_folder / name.str()).string(), side_by_side);
    if (!video.isOpened()) {
      video.open((run / "tracker_debug" / "association_replay.mp4").string(),
                 cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 5.0,
                 side_by_side.size());
    }
    if (video.isOpened()) video.write(side_by_side);
  }

  std::ostringstream summary;
  for (const auto& [cls, n] : counts) summary << "\n  " << cls << ": " << n;
  LOG(INFO) << "Association replay over " << frames.size() << " frames"
            << " (per detection):" << summary.str();
}

}  // namespace association_concept
