/*
 * Strongly typed ids (and other named scalars).
 *
 * Based on okvis::NamedId (OKVIS2,
 * okvis_common/include/okvis/FrameTypedefs.hpp, BSD-3-Clause, Copyright (c)
 * Autonomous Systems Lab / ETH Zurich, Smart Robotics Lab / Imperial College
 * London, Smart Robotics Lab / TUM), extended with a configurable underlying
 * type, arithmetic, hashing and streaming.
 */
#pragma once

#include <cstddef>
#include <functional>
#include <limits>
#include <ostream>
#include <string>
#include <type_traits>

namespace dyno {

/**
 * @brief A scalar with a name: one underlying value (an integer or a floating
 * point number) that is a distinct type for every Tag.
 *
 * Two NamedIds with different tags cannot be mixed: they cannot be
 * constructed, assigned, compared or combined with each other, so e.g. a frame
 * id cannot be passed where an object id is expected. The tag is only a name
 * and never needs a definition:
 *
 *   using FrameId = NamedId<struct FrameIdTag, std::size_t>;
 *
 * Conversion to and from numbers is explicit in both directions:
 *
 *   FrameId k(3);                        // from T: explicit constructor
 *   std::size_t i = static_cast<std::size_t>(k);  // out: explicit cast to
 *   double d = static_cast<double>(k);             // any arithmetic type
 *                                                  // (not bool)
 *
 * Arithmetic with the same NamedId or with a raw number keeps the NamedId type
 * (k + 1 and k - 1 are FrameIds), except the difference of two NamedIds,
 * which is a raw T (k - j is a number of frames, not a frame). Comparisons with
 * the same NamedId or with a raw T are allowed (k < 4); comparisons with
 * another NamedId type do not compile.
 *
 * The value is held by value and returned by value: there is no reference
 * accessor, so the only ways to change a NamedId are assignment from the same
 * NamedId type and the arithmetic operators.
 *
 * Same size and layout as T (trivially copyable), so containers of NamedIds
 * cost the same as containers of T.
 *
 * @tparam Tag name of the type (an incomplete struct is enough)
 * @tparam T underlying arithmetic type
 */
template <typename Tag, typename T>
class NamedId {
  static_assert(std::is_arithmetic_v<T>,
                "NamedId: the underlying type must be arithmetic");

  /// Raw numbers accepted in arithmetic and comparisons: any arithmetic type
  /// except bool, and no floating point when T is an integer (k * 0.1 would
  /// silently truncate 0.1 to 0: cast the id instead,
  /// static_cast<double>(k) * 0.1)
  template <typename U>
  static constexpr bool kIsRawNumber =
      std::is_arithmetic_v<U> && !std::is_same_v<U, bool> &&
      !(std::is_floating_point_v<U> && std::is_integral_v<T>);
  template <typename U>
  using EnableRaw = std::enable_if_t<kIsRawNumber<U>>;

 public:
  using value_type = T;
  using tag_type = Tag;

  /// @brief Value-initialised: 0 for integer and floating point T
  constexpr NamedId() noexcept = default;
  constexpr explicit NamedId(T value) noexcept : value_(value) {}

  // copy/move construction and assignment from the same NamedId type only
  constexpr NamedId(const NamedId&) noexcept = default;
  constexpr NamedId(NamedId&&) noexcept = default;
  constexpr NamedId& operator=(const NamedId&) noexcept = default;
  constexpr NamedId& operator=(NamedId&&) noexcept = default;

  /// @brief No assignment from anything else (a raw T, another NamedId):
  /// construct a NamedId explicitly instead
  template <typename U, typename = std::enable_if_t<
                            !std::is_same_v<std::decay_t<U>, NamedId>>>
  NamedId& operator=(U&&) = delete;

  /// @brief The value as any arithmetic type, by value; explicit only
  /// (static_cast<double>(k) is static_cast<double>(static_cast<T>(k))).
  /// Not bool: ids have no "truthiness" (frame 0 and the background object
  /// are real values), so if (k) does not compile
  template <typename U, typename = std::enable_if_t<std::is_arithmetic_v<U> &&
                                                    !std::is_same_v<U, bool>>>
  constexpr explicit operator U() const noexcept {
    return static_cast<U>(value_);
  }

  // ---- arithmetic with the same NamedId ----
  constexpr NamedId operator+(NamedId other) const noexcept {
    return NamedId(value_ + other.value_);
  }
  /// @brief The difference of two ids is a plain number (e.g. the number of
  /// frames between two frame ids), not an id. Unsigned T wraps if other is
  /// larger, as for T itself
  constexpr T operator-(NamedId other) const noexcept {
    return value_ - other.value_;
  }
  constexpr NamedId operator*(NamedId other) const noexcept {
    return NamedId(value_ * other.value_);
  }
  constexpr NamedId operator/(NamedId other) const noexcept {
    return NamedId(value_ / other.value_);
  }
  constexpr NamedId& operator+=(NamedId other) noexcept {
    value_ += other.value_;
    return *this;
  }

  // ---- arithmetic with a raw number (the result keeps the NamedId type) --
  // The number is converted to T first, as when T itself was used
  template <typename U, typename = EnableRaw<U>>
  constexpr NamedId operator+(U value) const noexcept {
    return NamedId(value_ + static_cast<T>(value));
  }
  template <typename U, typename = EnableRaw<U>>
  constexpr NamedId operator-(U value) const noexcept {
    return NamedId(value_ - static_cast<T>(value));
  }
  template <typename U, typename = EnableRaw<U>>
  constexpr NamedId operator*(U value) const noexcept {
    return NamedId(value_ * static_cast<T>(value));
  }
  template <typename U, typename = EnableRaw<U>>
  constexpr NamedId operator/(U value) const noexcept {
    return NamedId(value_ / static_cast<T>(value));
  }
  template <typename U, typename = EnableRaw<U>>
  constexpr NamedId& operator+=(U value) noexcept {
    value_ += static_cast<T>(value);
    return *this;
  }
  template <typename U, typename = EnableRaw<U>>
  constexpr NamedId& operator-=(U value) noexcept {
    value_ -= static_cast<T>(value);
    return *this;
  }

  // ---- increment / decrement ----
  constexpr NamedId& operator++() noexcept {
    ++value_;
    return *this;
  }
  constexpr NamedId operator++(int) noexcept {
    NamedId previous = *this;
    ++value_;
    return previous;
  }
  constexpr NamedId& operator--() noexcept {
    --value_;
    return *this;
  }
  constexpr NamedId operator--(int) noexcept {
    NamedId previous = *this;
    --value_;
    return previous;
  }

  // ---- comparison with the same NamedId ----
  constexpr bool operator==(NamedId other) const noexcept {
    return value_ == other.value_;
  }
  constexpr bool operator!=(NamedId other) const noexcept {
    return value_ != other.value_;
  }
  constexpr bool operator<(NamedId other) const noexcept {
    return value_ < other.value_;
  }
  constexpr bool operator<=(NamedId other) const noexcept {
    return value_ <= other.value_;
  }
  constexpr bool operator>(NamedId other) const noexcept {
    return value_ > other.value_;
  }
  constexpr bool operator>=(NamedId other) const noexcept {
    return value_ >= other.value_;
  }

  // ---- comparison with a raw number (both orders, converted to T) ----
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator==(NamedId a, U b) noexcept {
    return a.value_ == static_cast<T>(b);
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator!=(NamedId a, U b) noexcept {
    return a.value_ != static_cast<T>(b);
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator<(NamedId a, U b) noexcept {
    return a.value_ < static_cast<T>(b);
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator<=(NamedId a, U b) noexcept {
    return a.value_ <= static_cast<T>(b);
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator>(NamedId a, U b) noexcept {
    return a.value_ > static_cast<T>(b);
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator>=(NamedId a, U b) noexcept {
    return a.value_ >= static_cast<T>(b);
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator==(U a, NamedId b) noexcept {
    return b == a;
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator!=(U a, NamedId b) noexcept {
    return b != a;
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator<(U a, NamedId b) noexcept {
    return b > a;
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator<=(U a, NamedId b) noexcept {
    return b >= a;
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator>(U a, NamedId b) noexcept {
    return b < a;
  }
  template <typename U, typename = EnableRaw<U>>
  friend constexpr bool operator>=(U a, NamedId b) noexcept {
    return b <= a;
  }

  /// @brief raw number + NamedId (NamedId + number is a member)
  template <typename U, typename = EnableRaw<U>>
  friend constexpr NamedId operator+(U a, NamedId b) noexcept {
    return b + a;
  }
  /// @brief raw number * NamedId
  template <typename U, typename = EnableRaw<U>>
  friend constexpr NamedId operator*(U a, NamedId b) noexcept {
    return b * a;
  }

  /// @brief Streams the underlying value only
  friend std::ostream& operator<<(std::ostream& os, NamedId id) {
    return os << id.value_;
  }

  /// @brief Boost hashing (boost::hash, boost::unordered_flat_map), found by
  /// ADL
  friend std::size_t hash_value(NamedId id) noexcept {
    return std::hash<T>{}(id.value_);
  }

 private:
  T value_{};
};

/// @brief True for any NamedId type
template <typename U>
struct is_named_id : std::false_type {};
template <typename Tag, typename T>
struct is_named_id<NamedId<Tag, T>> : std::true_type {};
template <typename U>
inline constexpr bool is_named_id_v = is_named_id<U>::value;

/// @brief dyno::to_string overload: the underlying value as std::to_string
/// prints it (std::to_string cannot be overloaded for our types)
template <typename Tag, typename T>
std::string to_string(NamedId<Tag, T> id) {
  return std::to_string(static_cast<T>(id));
}

}  // namespace dyno

namespace std {
/// std::hash (std::unordered_map, phmap's default hasher)
template <typename Tag, typename T>
struct hash<dyno::NamedId<Tag, T>> {
  size_t operator()(dyno::NamedId<Tag, T> id) const noexcept {
    return hash<T>{}(static_cast<T>(id));
  }
};

/// std::numeric_limits forwarded to the underlying type, as the id type.
/// Without this, numeric_limits<FrameId>::max() would compile and silently
/// return FrameId() (0), the primary template's value for class types
template <typename Tag, typename T>
class numeric_limits<dyno::NamedId<Tag, T>> : public numeric_limits<T> {
  using Id = dyno::NamedId<Tag, T>;

 public:
  static constexpr Id min() noexcept { return Id(numeric_limits<T>::min()); }
  static constexpr Id max() noexcept { return Id(numeric_limits<T>::max()); }
  static constexpr Id lowest() noexcept {
    return Id(numeric_limits<T>::lowest());
  }
  static constexpr Id epsilon() noexcept {
    return Id(numeric_limits<T>::epsilon());
  }
  static constexpr Id quiet_NaN() noexcept {
    return Id(numeric_limits<T>::quiet_NaN());
  }
  static constexpr Id infinity() noexcept {
    return Id(numeric_limits<T>::infinity());
  }
};
}  // namespace std
