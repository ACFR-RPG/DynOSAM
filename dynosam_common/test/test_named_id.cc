#include <gtest/gtest.h>
#include <gtsam/base/FastMap.h>

#include <boost/container_hash/hash.hpp>
#include <cstdint>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "dynosam_common/NamedId.hpp"
#include "dynosam_common/StructuredContainers.hpp"

#if __has_include(<boost/unordered/unordered_flat_map.hpp>)
#include <boost/unordered/unordered_flat_map.hpp>
#define NAMED_ID_TEST_FLAT_MAP 1
#endif

using namespace dyno;

namespace {

using FrameIdT = NamedId<struct FrameIdTestTag, std::size_t>;
using ObjectIdT = NamedId<struct ObjectIdTestTag, int>;
using MeterT = NamedId<struct MeterTestTag, double>;

// ---- detection helpers: does an expression compile? ----
template <typename A, typename B, typename = void>
struct can_compare_eq : std::false_type {};
template <typename A, typename B>
struct can_compare_eq<
    A, B, std::void_t<decltype(std::declval<A>() == std::declval<B>())>>
    : std::true_type {};

template <typename A, typename B, typename = void>
struct can_compare_lt : std::false_type {};
template <typename A, typename B>
struct can_compare_lt<
    A, B, std::void_t<decltype(std::declval<A>() < std::declval<B>())>>
    : std::true_type {};

template <typename A, typename B, typename = void>
struct can_add : std::false_type {};
template <typename A, typename B>
struct can_add<A, B,
               std::void_t<decltype(std::declval<A>() + std::declval<B>())>>
    : std::true_type {};

}  // namespace

// ------------------------------------------------------------
// Compile-time safety
// ------------------------------------------------------------

TEST(NamedId, DifferentTagsAreDistinctTypes) {
  static_assert(!std::is_same_v<FrameIdT, ObjectIdT>);
  // no conversion between different NamedIds
  static_assert(!std::is_convertible_v<FrameIdT, ObjectIdT>);
  static_assert(!std::is_constructible_v<ObjectIdT, FrameIdT>);
  static_assert(!std::is_assignable_v<ObjectIdT&, FrameIdT>);
  // no comparison or arithmetic between different NamedIds
  static_assert(!can_compare_eq<FrameIdT, ObjectIdT>::value);
  static_assert(!can_compare_lt<FrameIdT, ObjectIdT>::value);
  static_assert(!can_add<FrameIdT, ObjectIdT>::value);
  SUCCEED();
}

TEST(NamedId, ConversionToAndFromTIsExplicit) {
  // from T: explicit construction only
  static_assert(std::is_constructible_v<FrameIdT, std::size_t>);
  static_assert(!std::is_convertible_v<std::size_t, FrameIdT>);
  static_assert(!std::is_assignable_v<FrameIdT&, std::size_t>);
  static_assert(!std::is_assignable_v<FrameIdT&, int>);
  // to T: explicit cast only
  static_assert(!std::is_convertible_v<FrameIdT, std::size_t>);
  static_assert(std::is_constructible_v<std::size_t, FrameIdT>);
  SUCCEED();
}

TEST(NamedId, ExplicitCastToAnyArithmeticType) {
  // explicit cast to any arithmetic type, as static_cast from T
  static_assert(std::is_constructible_v<double, FrameIdT>);
  static_assert(std::is_constructible_v<int, FrameIdT>);
  static_assert(std::is_constructible_v<std::uint64_t, ObjectIdT>);
  static_assert(!std::is_convertible_v<FrameIdT, double>);
  static_assert(!std::is_convertible_v<ObjectIdT, std::uint64_t>);
  // ...but not to bool (no "if (id)") and not to another NamedId
  static_assert(!std::is_constructible_v<bool, FrameIdT>);
  static_assert(!std::is_constructible_v<ObjectIdT, FrameIdT>);
  static_assert(!std::is_constructible_v<FrameIdT, MeterT>);
  EXPECT_DOUBLE_EQ(static_cast<double>(FrameIdT(7)), 7.0);
  EXPECT_EQ(static_cast<int>(FrameIdT(7)), 7);
  EXPECT_EQ(static_cast<std::uint64_t>(ObjectIdT(3)), 3u);
  EXPECT_EQ(static_cast<int>(MeterT(2.7)), 2);  // as static_cast<int>(2.7)
}

TEST(NamedId, AssignableFromSameType) {
  static_assert(std::is_copy_assignable_v<FrameIdT>);
  static_assert(std::is_move_assignable_v<FrameIdT>);
  FrameIdT a(1);
  const FrameIdT b(7);
  a = b;
  EXPECT_EQ(static_cast<std::size_t>(a), 7u);
  a = FrameIdT(9);
  EXPECT_EQ(static_cast<std::size_t>(a), 9u);
}

TEST(NamedId, SameLayoutAsUnderlyingType) {
  static_assert(sizeof(FrameIdT) == sizeof(std::size_t));
  static_assert(sizeof(ObjectIdT) == sizeof(int));
  static_assert(sizeof(MeterT) == sizeof(double));
  static_assert(std::is_trivially_copyable_v<FrameIdT>);
  static_assert(std::is_trivially_copyable_v<MeterT>);
  SUCCEED();
}

// ------------------------------------------------------------
// Construction and conversion
// ------------------------------------------------------------

TEST(NamedId, DefaultIsZero) {
  EXPECT_EQ(static_cast<std::size_t>(FrameIdT()), 0u);
  EXPECT_EQ(static_cast<int>(ObjectIdT()), 0);
  EXPECT_DOUBLE_EQ(static_cast<double>(MeterT()), 0.0);
}

TEST(NamedId, ValueRoundTrip) {
  EXPECT_EQ(static_cast<std::size_t>(FrameIdT(42)), 42u);
  EXPECT_EQ(static_cast<int>(ObjectIdT(-1)), -1);
  EXPECT_DOUBLE_EQ(static_cast<double>(MeterT(2.5)), 2.5);
}

TEST(NamedId, Constexpr) {
  constexpr FrameIdT k(3);
  constexpr FrameIdT k_next = k + 1;
  static_assert(static_cast<std::size_t>(k_next) == 4);
  static_assert(k < k_next);
  static_assert(k_next == 4u);
  SUCCEED();
}

// ------------------------------------------------------------
// Arithmetic
// ------------------------------------------------------------

TEST(NamedId, ArithmeticWithSameTypeKeepsType) {
  const FrameIdT a(5), b(3);
  static_assert(std::is_same_v<decltype(a + b), FrameIdT>);
  EXPECT_EQ(a + b, FrameIdT(8));
  EXPECT_EQ(a * b, FrameIdT(15));
  EXPECT_EQ(a / b, FrameIdT(1));

  const MeterT m(3.0), n(1.5);
  EXPECT_DOUBLE_EQ(static_cast<double>(m / n), 2.0);
  EXPECT_DOUBLE_EQ(static_cast<double>(m * n), 4.5);
}

TEST(NamedId, DifferenceOfIdsIsRawValue) {
  const FrameIdT k(5), j(3);
  static_assert(std::is_same_v<decltype(k - j), std::size_t>);
  EXPECT_EQ(k - j, 2u);
  const ObjectIdT a(2), b(7);
  static_assert(std::is_same_v<decltype(a - b), int>);
  EXPECT_EQ(a - b, -5);
  const MeterT m(3.0), n(1.25);
  static_assert(std::is_same_v<decltype(m - n), double>);
  EXPECT_DOUBLE_EQ(m - n, 1.75);
  // an id minus a raw value is still an id (stepping back)
  static_assert(std::is_same_v<decltype(k - 1), FrameIdT>);
}

TEST(NamedId, ArithmeticWithRawValueKeepsType) {
  const FrameIdT k(10);
  static_assert(std::is_same_v<decltype(k - 1), FrameIdT>);
  static_assert(std::is_same_v<decltype(1 + k), FrameIdT>);
  EXPECT_EQ(k - 1, FrameIdT(9));
  EXPECT_EQ(k + 2, FrameIdT(12));
  EXPECT_EQ(2 + k, FrameIdT(12));
  EXPECT_EQ(k * 3, FrameIdT(30));
  EXPECT_EQ(3 * k, FrameIdT(30));
  EXPECT_EQ(k / 2, FrameIdT(5));
}

TEST(NamedId, NumericLimitsForwardToUnderlyingType) {
  // without the specialisation these would compile and return 0
  static_assert(std::numeric_limits<FrameIdT>::is_specialized);
  static_assert(std::numeric_limits<FrameIdT>::max() ==
                FrameIdT(std::numeric_limits<std::size_t>::max()));
  static_assert(std::numeric_limits<ObjectIdT>::min() ==
                ObjectIdT(std::numeric_limits<int>::min()));
  static_assert(
      std::is_same_v<decltype(std::numeric_limits<FrameIdT>::max()), FrameIdT>);
  static_assert(!std::numeric_limits<FrameIdT>::is_signed);
  static_assert(std::numeric_limits<ObjectIdT>::is_signed);
  SUCCEED();
}

TEST(NamedId, NoFloatingPointArithmeticOnIntegerIds) {
  // k * 0.1 would truncate 0.1 to 0: does not compile, cast the id instead
  static_assert(!can_add<FrameIdT, double>::value);
  static_assert(!can_compare_lt<FrameIdT, double>::value);
  static_assert(!can_compare_eq<double, ObjectIdT>::value);
  // integer numbers of other types are fine (converted to T, as before)
  static_assert(can_add<FrameIdT, int>::value);
  static_assert(can_compare_lt<FrameIdT, long>::value);
  // floating point ids take any number
  static_assert(can_add<MeterT, int>::value);
  static_assert(can_add<MeterT, float>::value);
  // bool is not a number here
  static_assert(!can_add<FrameIdT, bool>::value);
  EXPECT_DOUBLE_EQ(static_cast<double>(FrameIdT(3)) * 0.1, 0.30000000000000004);
  EXPECT_DOUBLE_EQ(static_cast<double>(MeterT(3.0) * 2), 6.0);
}

TEST(NamedId, CompoundAssignment) {
  FrameIdT k(1);
  k += 4;
  EXPECT_EQ(k, FrameIdT(5));
  k -= 2;
  EXPECT_EQ(k, FrameIdT(3));
  k += FrameIdT(7);
  EXPECT_EQ(k, FrameIdT(10));
}

TEST(NamedId, IncrementDecrement) {
  FrameIdT k(5);
  EXPECT_EQ(++k, FrameIdT(6));
  EXPECT_EQ(k++, FrameIdT(6));
  EXPECT_EQ(k, FrameIdT(7));
  EXPECT_EQ(--k, FrameIdT(6));
  EXPECT_EQ(k--, FrameIdT(6));
  EXPECT_EQ(k, FrameIdT(5));
}

TEST(NamedId, LoopOverRange) {
  std::vector<std::size_t> seen;
  for (FrameIdT k(2); k < FrameIdT(5); ++k) {
    seen.push_back(static_cast<std::size_t>(k));
  }
  EXPECT_EQ(seen, (std::vector<std::size_t>{2, 3, 4}));
}

// ------------------------------------------------------------
// Comparison
// ------------------------------------------------------------

TEST(NamedId, ComparisonWithSameType) {
  const ObjectIdT a(1), b(2), c(1);
  EXPECT_TRUE(a < b);
  EXPECT_TRUE(a <= c);
  EXPECT_TRUE(b > a);
  EXPECT_TRUE(b >= a);
  EXPECT_TRUE(a == c);
  EXPECT_TRUE(a != b);
}

TEST(NamedId, ComparisonWithRawValueBothOrders) {
  const FrameIdT k(5);
  EXPECT_TRUE(k == 5u);
  EXPECT_TRUE(k != 3u);
  EXPECT_TRUE(k < 6u);
  EXPECT_TRUE(k <= 5u);
  EXPECT_TRUE(k > 4u);
  EXPECT_TRUE(k >= 5u);
  EXPECT_TRUE(5u == k);
  EXPECT_TRUE(3u != k);
  EXPECT_TRUE(4u < k);
  EXPECT_TRUE(5u <= k);
  EXPECT_TRUE(6u > k);
  EXPECT_TRUE(5u >= k);
  // integer literals of another integral type also work (converted to T)
  EXPECT_TRUE(k == 5);
  EXPECT_TRUE(k < 6);
}

// ------------------------------------------------------------
// Containers, hashing and streaming
// ------------------------------------------------------------

TEST(NamedId, OrderedContainers) {
  std::set<FrameIdT> frames{FrameIdT(3), FrameIdT(1), FrameIdT(2)};
  EXPECT_EQ(*frames.begin(), FrameIdT(1));
  gtsam::FastMap<FrameIdT, int> map;
  map[FrameIdT(4)] = 40;
  EXPECT_EQ(map.at(FrameIdT(4)), 40);
}

TEST(NamedId, StdHashing) {
  EXPECT_EQ(std::hash<FrameIdT>{}(FrameIdT(7)), std::hash<std::size_t>{}(7));
  std::unordered_map<ObjectIdT, int> map;
  map[ObjectIdT(5)] = 42;
  EXPECT_EQ(map.at(ObjectIdT(5)), 42);
  std::unordered_set<MeterT> meters{MeterT(1.5), MeterT(1.5)};
  EXPECT_EQ(meters.size(), 1u);
  FastUnorderedMap<FrameIdT, int> fast_map;
  fast_map[FrameIdT(3)] = 30;
  EXPECT_EQ(fast_map.at(FrameIdT(3)), 30);
}

TEST(NamedId, BoostHashing) {
  EXPECT_EQ(boost::hash<FrameIdT>{}(FrameIdT(7)), std::hash<std::size_t>{}(7));
#ifdef NAMED_ID_TEST_FLAT_MAP
  boost::unordered_flat_map<FrameIdT, int> flat_map;
  flat_map[FrameIdT(2)] = 20;
  EXPECT_EQ(flat_map.at(FrameIdT(2)), 20);
#endif
}

TEST(NamedId, StreamsUnderlyingValue) {
  std::stringstream ss;
  ss << FrameIdT(12) << " " << ObjectIdT(-1) << " " << MeterT(4.5);
  EXPECT_EQ(ss.str(), "12 -1 4.5");
}
