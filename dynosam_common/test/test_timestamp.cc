#include <gtest/gtest.h>

#include <boost/container_hash/hash.hpp>
#include <chrono>
#include <set>
#include <sstream>
#include <unordered_map>

#include "dynosam_common/Timestamp.hpp"

using dyno::Timestamp;
using namespace std::chrono_literals;

// ------------------------------------------------------------
// Compile-time behaviour
// ------------------------------------------------------------

TEST(Timestamp, NoImplicitDoubleConversion) {
  static_assert(!std::is_convertible_v<double, Timestamp>);
  static_assert(!std::is_convertible_v<Timestamp, double>);
  static_assert(!std::is_convertible_v<int64_t, Timestamp>);
  // chrono durations carry their unit, so they convert implicitly
  static_assert(std::is_convertible_v<std::chrono::milliseconds, Timestamp>);
  static_assert(
      std::is_convertible_v<std::chrono::duration<double>, Timestamp>);
  static_assert(sizeof(Timestamp) == sizeof(int64_t));
  static_assert(std::is_trivially_copyable_v<Timestamp>);
  SUCCEED();
}

TEST(Timestamp, Constexpr) {
  constexpr Timestamp t(2, 500000000u);
  static_assert(t.nanoseconds() == 2500000000);
  static_assert(t.sec() == 2 && t.nanosec() == 500000000u);
  static_assert(Timestamp(1s) + Timestamp(500ms) < t + Timestamp(1ns));
  SUCCEED();
}

// ------------------------------------------------------------
// Construction and conversion
// ------------------------------------------------------------

TEST(Timestamp, DefaultIsZero) { EXPECT_EQ(Timestamp().nanoseconds(), 0); }

TEST(Timestamp, FromSecAndNanosec) {
  const Timestamp t(1796622333, 406123456u);
  EXPECT_EQ(t.nanoseconds(), 1796622333406123456);
  EXPECT_EQ(t.sec(), 1796622333);
  EXPECT_EQ(t.nanosec(), 406123456u);
}

TEST(Timestamp, NegativeSplitRoundsDown) {
  const Timestamp t = Timestamp::fromNanoseconds(-500000000);  // -0.5 s
  EXPECT_EQ(t.sec(), -1);
  EXPECT_EQ(t.nanosec(), 500000000u);
  EXPECT_DOUBLE_EQ(t.seconds(), -0.5);
  // round trip through the split
  EXPECT_EQ(Timestamp(t.sec(), t.nanosec()), t);
  EXPECT_EQ(Timestamp::fromNanoseconds(-2000000000).sec(), -2);
  EXPECT_EQ(Timestamp::fromNanoseconds(-2000000000).nanosec(), 0u);
}

TEST(Timestamp, FromChrono) {
  EXPECT_EQ(Timestamp(3s).nanoseconds(), 3000000000);
  EXPECT_EQ(Timestamp(10ms).nanoseconds(), 10000000);
  EXPECT_EQ(Timestamp(7ns).nanoseconds(), 7);
  // floating point durations are rounded to the nearest ns
  EXPECT_EQ(
      Timestamp(std::chrono::duration<double>(1.0000000016)).nanoseconds(),
      1000000002);
}

TEST(Timestamp, ToChrono) {
  const Timestamp t = Timestamp::fromNanoseconds(1999999999);
  EXPECT_EQ(t.toChrono(), std::chrono::nanoseconds(1999999999));
  // integer units truncate towards zero, like std::chrono::duration_cast
  EXPECT_EQ(t.toChrono<std::chrono::seconds>(), 1s);
  EXPECT_EQ(t.toChrono<std::chrono::milliseconds>(), 1999ms);
  EXPECT_DOUBLE_EQ(t.toChrono<std::chrono::duration<double>>().count(),
                   1.999999999);
}

TEST(Timestamp, FromSecondsRoundsToNearestNanosecond) {
  EXPECT_EQ(Timestamp::fromSeconds(0.1).nanoseconds(), 100000000);
  EXPECT_EQ(Timestamp::fromSeconds(-0.25).nanoseconds(), -250000000);
  EXPECT_EQ(Timestamp::fromSeconds(1.0000000004).nanoseconds(), 1000000000);
}

// ------------------------------------------------------------
// Precision: the reason for the type
// ------------------------------------------------------------

TEST(Timestamp, EpochTimesAreExactWhereDoubleIsNot) {
  // two camera frames 1 ns apart at an epoch time
  const Timestamp t0(1796622333, 406123456u);
  const Timestamp t1 = t0 + 1ns;
  EXPECT_EQ((t1 - t0).nanoseconds(), 1);
  EXPECT_NE(t0, t1);
  // the same as doubles cannot tell them apart (resolution ~240 ns)
  const double d0 = 1796622333.406123456, d1 = d0 + 1e-9;
  EXPECT_EQ(d0, d1);
}

TEST(Timestamp, SecondsOfADifferenceIsPrecise) {
  const Timestamp t0(1796622333, 406123456u);
  const Timestamp t1(1796622333, 416123789u);
  // dt in integers first, then to double: exact to the ns
  EXPECT_DOUBLE_EQ((t1 - t0).seconds(), 0.010000333);
}

// ------------------------------------------------------------
// Arithmetic
// ------------------------------------------------------------

TEST(Timestamp, TimeAndDifferenceAreTheSameType) {
  const Timestamp t0(10, 0u);
  const Timestamp t1(10, 250000000u);
  const Timestamp dt = t1 - t0;
  static_assert(std::is_same_v<decltype(t1 - t0), Timestamp>);
  EXPECT_EQ(dt, Timestamp(250ms));
  EXPECT_EQ(t0 + dt, t1);
  EXPECT_EQ(t1 - dt, t0);
}

TEST(Timestamp, ArithmeticWithChrono) {
  Timestamp t(5s);
  EXPECT_EQ(t + 10ms, Timestamp(5010ms));
  EXPECT_EQ(t - 1s, Timestamp(4s));
  EXPECT_EQ(250ms + t, Timestamp(5250ms));
  t += 500ms;
  EXPECT_EQ(t, Timestamp(5500ms));
  t -= 2s;
  EXPECT_EQ(t, Timestamp(3500ms));
}

TEST(Timestamp, Negation) {
  const Timestamp dt = Timestamp(2s) - Timestamp(3s);
  EXPECT_EQ(dt, -Timestamp(1s));
  EXPECT_EQ(abs(dt), Timestamp(1s));
  EXPECT_EQ(abs(Timestamp(1s)), Timestamp(1s));
}

TEST(Timestamp, ScalingRoundsToNearestNanosecond) {
  const Timestamp dt(1s);
  EXPECT_EQ(dt * 0.5, Timestamp(500ms));
  EXPECT_EQ(0.5 * dt, Timestamp(500ms));
  EXPECT_EQ(dt / 4.0, Timestamp(250ms));
  EXPECT_EQ(Timestamp(1ns) * 0.4, Timestamp());
  EXPECT_EQ(Timestamp(1ns) * 0.6, Timestamp(1ns));
}

TEST(Timestamp, RatioOfTimes) {
  const Timestamp t0(100s), t1(102s), t(100500ms);
  EXPECT_DOUBLE_EQ((t - t0) / (t1 - t0), 0.25);
}

// ------------------------------------------------------------
// Comparison, containers, hashing, streaming
// ------------------------------------------------------------

TEST(Timestamp, Comparison) {
  const Timestamp a(1s), b(2s);
  EXPECT_TRUE(a < b);
  EXPECT_TRUE(a <= Timestamp(1s));
  EXPECT_TRUE(b > a);
  EXPECT_TRUE(b >= a);
  EXPECT_TRUE(a == 1000ms);
  EXPECT_TRUE(a != b);
  // against chrono durations, both orders
  EXPECT_TRUE(Timestamp(4ms) < 5ms);
  EXPECT_TRUE(5ms > Timestamp(4ms));
}

TEST(Timestamp, OrderedAndHashedContainers) {
  std::set<Timestamp> times{Timestamp(3s), Timestamp(1s), Timestamp(2s)};
  EXPECT_EQ(*times.begin(), Timestamp(1s));
  std::unordered_map<Timestamp, int> map;
  map[Timestamp(1796622333, 1u)] = 1;
  map[Timestamp(1796622333, 2u)] = 2;  // 1 ns apart: distinct keys
  EXPECT_EQ(map.size(), 2u);
  EXPECT_EQ(std::hash<Timestamp>{}(Timestamp(7ns)), std::hash<int64_t>{}(7));
  EXPECT_EQ(boost::hash<Timestamp>{}(Timestamp(7ns)), std::hash<int64_t>{}(7));
}

TEST(Timestamp, StreamsExactSeconds) {
  std::stringstream ss;
  ss << Timestamp(1796622333, 406123456u) << " " << Timestamp(5ms) << " "
     << Timestamp::fromNanoseconds(-500000000);
  EXPECT_EQ(ss.str(), "1796622333.406123456 0.005000000 -0.500000000");
  // the stream's fill character is restored
  ss.str("");
  ss << std::setw(4) << 7;
  EXPECT_EQ(ss.str(), "   7");
}

// ------------------------------------------------------------
// dyno::Timestamps: Timestamp as an Eigen scalar (Types.hpp NumTraits)
// ------------------------------------------------------------

#include "dynosam_common/Types.hpp"

TEST(Timestamps, EigenStorageResizeAndBlocks) {
  // the operations the IMU buffer uses on a Timestamps row vector
  dyno::Timestamps stamps(1, 3);
  for (int i = 0; i < 3; ++i) stamps(i) = Timestamp(10 + i, 0);
  EXPECT_EQ(stamps.cols(), 3);
  EXPECT_EQ(stamps(1), Timestamp(11, 0));

  // conservativeResize keeps values; new columns are default constructed
  stamps.conservativeResize(Eigen::NoChange, 5);
  EXPECT_EQ(stamps(2), Timestamp(12, 0));
  stamps.rightCols<1>()(0) = Timestamp(20, 5);
  EXPECT_EQ(stamps(4).nanoseconds(), 20000000005);

  dyno::Timestamps tmp(1, 2);
  tmp << Timestamp(1, 1), Timestamp(2, 2);
  stamps.middleCols(1, tmp.cols()) = tmp;
  EXPECT_EQ(stamps(1), Timestamp(1, 1));
  EXPECT_EQ(stamps(2), Timestamp(2, 2));
  stamps.leftCols<1>()(0) = Timestamp(0, 7);
  EXPECT_EQ(stamps(0).nanoseconds(), 7);

  // copies and equality are exact
  const dyno::Timestamps copy = stamps;
  EXPECT_TRUE(copy == stamps);

  // a default constructed vector of size n holds 0 ns
  dyno::Timestamps zeros(1, 2);
  EXPECT_EQ(zeros(0), Timestamp());
}

TEST(Timestamps, NumTraitsLimitsAreNotZero) {
  EXPECT_EQ(Eigen::NumTraits<Timestamp>::highest().nanoseconds(),
            std::numeric_limits<int64_t>::max());
  EXPECT_EQ(Eigen::NumTraits<Timestamp>::lowest().nanoseconds(),
            std::numeric_limits<int64_t>::lowest());
}

TEST(Timestamps, StreamsExactly) {
  dyno::Timestamps stamps(1, 2);
  stamps << Timestamp(1, 5), Timestamp(2, 0);
  std::stringstream ss;
  ss << stamps;
  EXPECT_NE(ss.str().find("1.000000005"), std::string::npos) << ss.str();
}

TEST(Timestamp, NumericLimitsForwardToInt64) {
  // the primary template would silently give Timestamp() (0) for max()
  static_assert(std::numeric_limits<Timestamp>::is_specialized);
  EXPECT_EQ(std::numeric_limits<Timestamp>::max().nanoseconds(),
            std::numeric_limits<int64_t>::max());
  EXPECT_EQ(std::numeric_limits<Timestamp>::lowest().nanoseconds(),
            std::numeric_limits<int64_t>::lowest());
  EXPECT_EQ(std::numeric_limits<Timestamp>::epsilon().nanoseconds(), 1);
  EXPECT_GT(std::numeric_limits<Timestamp>::max(), Timestamp(1000000, 0));
}

TEST(Timestamp, SignPredicates) {
  static_assert(Timestamp::fromNanoseconds(-1).isNegative());
  EXPECT_TRUE(Timestamp::fromNanoseconds(-1).isNegative());
  EXPECT_FALSE(Timestamp::fromNanoseconds(-1).isZero());
  EXPECT_FALSE(Timestamp::fromNanoseconds(-1).isPositive());

  EXPECT_TRUE(Timestamp().isZero());
  EXPECT_FALSE(Timestamp().isNegative());
  EXPECT_FALSE(Timestamp().isPositive());

  EXPECT_TRUE(Timestamp::fromNanoseconds(1).isPositive());
  // a difference keeps its sign
  EXPECT_TRUE((Timestamp(1, 0) - Timestamp(2, 0)).isNegative());
}
