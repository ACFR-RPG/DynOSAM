/*
 * Eigen support for dyno::Timestamp (Eigen::NumTraits), so that Timestamp can
 * be the scalar of an Eigen matrix (dyno::Timestamps in Types.hpp).
 *
 * Kept out of Timestamp.hpp so that header stays free of Eigen.
 */
#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <limits>

#include "dynosam_common/Timestamp.hpp"

namespace Eigen {
/**
 * @brief Lets Timestamp be the scalar of an Eigen matrix (dyno::Timestamps).
 *
 * Only storage, indexing, resizing, block copies and printing are meant to be
 * used: Timestamp has no multiplication by a Timestamp, so Eigen linear
 * algebra on Timestamps does not compile (as intended). highest()/lowest()
 * are given explicitly (std::numeric_limits<Timestamp> is also specialised,
 * in Timestamp.hpp).
 */
template <>
struct NumTraits<dyno::Timestamp> : GenericNumTraits<dyno::Timestamp> {
  typedef dyno::Timestamp Real;
  typedef dyno::Timestamp NonInteger;
  typedef dyno::Timestamp Nested;
  typedef dyno::Timestamp Literal;
  enum {
    IsComplex = 0,
    IsInteger = 1,
    IsSigned = 1,
    // has a non-trivial default constructor (0 ns): Eigen must construct it
    RequireInitialization = 1,
    ReadCost = 1,
    AddCost = 1,
    MulCost = 1
  };
  static inline Real epsilon() { return dyno::Timestamp(); }
  static inline Real dummy_precision() { return dyno::Timestamp(); }
  static inline int digits10() { return 0; }
  static inline Real highest() {
    return dyno::Timestamp::fromNanoseconds(
        std::numeric_limits<int64_t>::max());
  }
  static inline Real lowest() {
    return dyno::Timestamp::fromNanoseconds(
        std::numeric_limits<int64_t>::lowest());
  }
};
}  // namespace Eigen
