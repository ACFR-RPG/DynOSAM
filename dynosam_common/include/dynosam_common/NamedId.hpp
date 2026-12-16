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
#include <ostream>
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
 * Conversion to and from the underlying type is explicit in both directions:
 *
 *   FrameId k(3);                        // from T: explicit constructor
 *   std::size_t i = static_cast<std::size_t>(k);  // to T: explicit cast
 *
 * Arithmetic with the same NamedId or with a raw T keeps the NamedId type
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

  /// @brief The underlying value, by value
  constexpr explicit operator T() const noexcept { return value_; }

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

  // ---- arithmetic with a raw T (the result keeps the NamedId type) ----
  constexpr NamedId operator+(T value) const noexcept {
    return NamedId(value_ + value);
  }
  constexpr NamedId operator-(T value) const noexcept {
    return NamedId(value_ - value);
  }
  constexpr NamedId operator*(T value) const noexcept {
    return NamedId(value_ * value);
  }
  constexpr NamedId operator/(T value) const noexcept {
    return NamedId(value_ / value);
  }
  constexpr NamedId& operator+=(T value) noexcept {
    value_ += value;
    return *this;
  }
  constexpr NamedId& operator-=(T value) noexcept {
    value_ -= value;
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

  // ---- comparison with a raw T (both orders) ----
  friend constexpr bool operator==(NamedId a, T b) noexcept {
    return a.value_ == b;
  }
  friend constexpr bool operator!=(NamedId a, T b) noexcept {
    return a.value_ != b;
  }
  friend constexpr bool operator<(NamedId a, T b) noexcept {
    return a.value_ < b;
  }
  friend constexpr bool operator<=(NamedId a, T b) noexcept {
    return a.value_ <= b;
  }
  friend constexpr bool operator>(NamedId a, T b) noexcept {
    return a.value_ > b;
  }
  friend constexpr bool operator>=(NamedId a, T b) noexcept {
    return a.value_ >= b;
  }
  friend constexpr bool operator==(T a, NamedId b) noexcept { return b == a; }
  friend constexpr bool operator!=(T a, NamedId b) noexcept { return b != a; }
  friend constexpr bool operator<(T a, NamedId b) noexcept { return b > a; }
  friend constexpr bool operator<=(T a, NamedId b) noexcept { return b >= a; }
  friend constexpr bool operator>(T a, NamedId b) noexcept { return b < a; }
  friend constexpr bool operator>=(T a, NamedId b) noexcept { return b <= a; }

  /// @brief raw T + NamedId (NamedId + T is a member)
  friend constexpr NamedId operator+(T a, NamedId b) noexcept { return b + a; }
  /// @brief raw T * NamedId
  friend constexpr NamedId operator*(T a, NamedId b) noexcept { return b * a; }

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

}  // namespace dyno

namespace std {
/// std::hash (std::unordered_map, phmap's default hasher)
template <typename Tag, typename T>
struct hash<dyno::NamedId<Tag, T>> {
  size_t operator()(dyno::NamedId<Tag, T> id) const noexcept {
    return hash<T>{}(static_cast<T>(id));
  }
};
}  // namespace std
