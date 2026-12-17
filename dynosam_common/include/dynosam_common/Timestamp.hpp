/*
 * Timestamp: an exact time (or time difference) in integer nanoseconds.
 *
 * Modelled on rclcpp::Time / rclcpp::Duration (one int64_t nanosecond count),
 * without ROS dependencies or a clock type, and with std::chrono durations
 * taking the place of rclcpp::Duration at the boundaries.
 */
#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <ostream>

namespace dyno {

/**
 * @brief A point in time or a time difference, held as one int64_t count of
 * nanoseconds.
 *
 * Why: a double of epoch seconds (~1.8e9 s) resolves only ~240 ns and loses
 * more with every arithmetic step. An integer nanosecond count is exact to
 * 1 ns over +-292 years, and every operation is one integer operation (no
 * sec/nsec normalisation).
 *
 * Time and time difference are the same type: t1 - t0 is a Timestamp (a dt),
 * and a dt can be added to a time.
 *
 * Construction:
 *  - Timestamp(sec, nanosec)         the ROS message split
 *  - Timestamp(std::chrono duration) implicit: the units are part of the
 *                                    chrono type (Timestamp dt = 10ms;)
 *  - Timestamp::fromNanoseconds(ns)  exact
 *  - Timestamp::fromSeconds(s)       from a double, rounded to the nearest ns:
 *                                    only as exact as the double (~240 ns at
 *                                    epoch times); prefer integer sources
 * There is deliberately no implicit conversion from or to double.
 *
 * Out: nanoseconds() (exact), sec()/nanosec() (exact split, nanosec in
 * [0, 1e9)), toChrono<D>() and seconds() (a double: for maths on small
 * differences and for display; convert differences, not epoch times, when
 * precision matters).
 *
 * Arithmetic does not check for int64_t overflow (+-292 years).
 */
class Timestamp {
 public:
  static constexpr int64_t kNanosecondsPerSecond = 1000000000;

  /// @brief 0 ns
  constexpr Timestamp() noexcept = default;

  /// @brief From whole seconds and nanoseconds (e.g. a ROS
  /// builtin_interfaces/Time); nanosec may exceed 1e9, it is added as is
  constexpr Timestamp(int64_t sec, uint32_t nanosec) noexcept
      : ns_(sec * kNanosecondsPerSecond + static_cast<int64_t>(nanosec)) {}

  /// @brief From any std::chrono duration (implicit: the unit is in the type).
  /// Floating point durations are rounded to the nearest nanosecond
  template <class Rep, class Period>
  constexpr Timestamp(std::chrono::duration<Rep, Period> d)
      : ns_(toNanoseconds(d)) {}

  /// @brief Exact
  static constexpr Timestamp fromNanoseconds(int64_t ns) noexcept {
    Timestamp t;
    t.ns_ = ns;
    return t;
  }

  /// @brief From seconds as a double, rounded to the nearest nanosecond
  static Timestamp fromSeconds(double seconds) noexcept {
    return fromNanoseconds(static_cast<int64_t>(
        std::llround(seconds * static_cast<double>(kNanosecondsPerSecond))));
  }

  /// @brief Exact nanosecond count
  constexpr int64_t nanoseconds() const noexcept { return ns_; }

  // ---- sign (meaningful for a time point and for a time difference) ----
  /// @brief Strictly before 0 ns (e.g. a dt where t1 precedes t0)
  constexpr bool isNegative() const noexcept { return ns_ < 0; }
  /// @brief Exactly 0 ns
  constexpr bool isZero() const noexcept { return ns_ == 0; }
  /// @brief Strictly after 0 ns
  constexpr bool isPositive() const noexcept { return ns_ > 0; }

  /// @brief Whole seconds, rounded down (so -0.5 s is sec -1, nanosec 5e8)
  constexpr int64_t sec() const noexcept {
    int64_t s = ns_ / kNanosecondsPerSecond;
    if (ns_ % kNanosecondsPerSecond < 0) --s;
    return s;
  }

  /// @brief Nanoseconds after sec(), in [0, 1e9)
  constexpr uint32_t nanosec() const noexcept {
    return static_cast<uint32_t>(ns_ - sec() * kNanosecondsPerSecond);
  }

  /// @brief Seconds as a double (sec() + nanosec() * 1e-9)
  double seconds() const noexcept {
    return static_cast<double>(sec()) + static_cast<double>(nanosec()) * 1e-9;
  }

  /// @brief As a std::chrono duration; integer target units truncate towards
  /// zero (std::chrono::duration_cast)
  template <class Duration = std::chrono::nanoseconds>
  constexpr Duration toChrono() const {
    return std::chrono::duration_cast<Duration>(std::chrono::nanoseconds(ns_));
  }

  // ---- arithmetic (chrono durations convert implicitly to Timestamp) ----
  friend constexpr Timestamp operator+(Timestamp a, Timestamp b) noexcept {
    return fromNanoseconds(a.ns_ + b.ns_);
  }
  friend constexpr Timestamp operator-(Timestamp a, Timestamp b) noexcept {
    return fromNanoseconds(a.ns_ - b.ns_);
  }
  constexpr Timestamp& operator+=(Timestamp other) noexcept {
    ns_ += other.ns_;
    return *this;
  }
  constexpr Timestamp& operator-=(Timestamp other) noexcept {
    ns_ -= other.ns_;
    return *this;
  }
  constexpr Timestamp operator-() const noexcept {
    return fromNanoseconds(-ns_);
  }

  /// @brief Scaling (e.g. half a dt), rounded to the nearest nanosecond.
  /// Meant for time differences: scaling an epoch time is only as exact as a
  /// double
  friend Timestamp operator*(Timestamp t, double scale) noexcept {
    return fromNanoseconds(
        static_cast<int64_t>(std::llround(static_cast<double>(t.ns_) * scale)));
  }
  friend Timestamp operator*(double scale, Timestamp t) noexcept {
    return t * scale;
  }
  friend Timestamp operator/(Timestamp t, double divisor) noexcept {
    return fromNanoseconds(static_cast<int64_t>(
        std::llround(static_cast<double>(t.ns_) / divisor)));
  }
  /// @brief Ratio of two times (e.g. an interpolation weight
  /// (t - t0) / (t1 - t0))
  friend double operator/(Timestamp a, Timestamp b) noexcept {
    return static_cast<double>(a.ns_) / static_cast<double>(b.ns_);
  }

  // ---- comparison (also against chrono durations: dt < 5ms) ----
  friend constexpr bool operator==(Timestamp a, Timestamp b) noexcept {
    return a.ns_ == b.ns_;
  }
  friend constexpr bool operator!=(Timestamp a, Timestamp b) noexcept {
    return a.ns_ != b.ns_;
  }
  friend constexpr bool operator<(Timestamp a, Timestamp b) noexcept {
    return a.ns_ < b.ns_;
  }
  friend constexpr bool operator<=(Timestamp a, Timestamp b) noexcept {
    return a.ns_ <= b.ns_;
  }
  friend constexpr bool operator>(Timestamp a, Timestamp b) noexcept {
    return a.ns_ > b.ns_;
  }
  friend constexpr bool operator>=(Timestamp a, Timestamp b) noexcept {
    return a.ns_ >= b.ns_;
  }

  /// @brief Seconds with all 9 decimals, printed from the integers (exact),
  /// e.g. 1796622333.406123456 or -0.500000000
  friend std::ostream& operator<<(std::ostream& os, Timestamp t) {
    const int64_t abs_ns = t.ns_ < 0 ? -t.ns_ : t.ns_;
    const char fill = os.fill();
    os << (t.ns_ < 0 ? "-" : "") << abs_ns / kNanosecondsPerSecond << '.'
       << std::setw(9) << std::setfill('0') << abs_ns % kNanosecondsPerSecond
       << std::setfill(fill);
    return os;
  }

  /// @brief Boost hashing (boost::hash, boost::unordered_flat_map), found by
  /// ADL
  friend std::size_t hash_value(Timestamp t) noexcept {
    return std::hash<int64_t>{}(t.ns_);
  }

 private:
  template <class Rep, class Period>
  static constexpr int64_t toNanoseconds(std::chrono::duration<Rep, Period> d) {
    if constexpr (std::is_floating_point_v<Rep>) {
      return std::chrono::round<std::chrono::nanoseconds>(d).count();
    } else {
      return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
    }
  }

  int64_t ns_{0};
};

/// @brief Absolute value (e.g. of a time difference)
constexpr Timestamp abs(Timestamp t) noexcept {
  return t.isNegative() ? -t : t;
}

}  // namespace dyno

namespace std {
/// std::numeric_limits forwarded to int64_t nanoseconds, as Timestamps.
/// Without this, numeric_limits<Timestamp>::max() would compile and silently
/// return Timestamp() (0), the primary template's value for class types
template <>
class numeric_limits<dyno::Timestamp> : public numeric_limits<int64_t> {
  using T = dyno::Timestamp;

 public:
  static constexpr T min() noexcept {
    return T::fromNanoseconds(numeric_limits<int64_t>::min());
  }
  static constexpr T max() noexcept {
    return T::fromNanoseconds(numeric_limits<int64_t>::max());
  }
  static constexpr T lowest() noexcept {
    return T::fromNanoseconds(numeric_limits<int64_t>::lowest());
  }
  /// the smallest step: 1 ns
  static constexpr T epsilon() noexcept { return T::fromNanoseconds(1); }
};

/// std::hash (std::unordered_map, phmap's default hasher)
template <>
struct hash<dyno::Timestamp> {
  size_t operator()(dyno::Timestamp t) const noexcept {
    return hash<int64_t>{}(t.nanoseconds());
  }
};
}  // namespace std
