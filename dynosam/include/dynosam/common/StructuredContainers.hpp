/*
 *   Copyright (c) 2026 ACFR-RPG, University of Sydney, Jesse Morris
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

#include <memory>
#include <set>

#include "dynosam_common/StructuredContainers.hpp"
#include "dynosam_common/Types.hpp"

// DynoSAM 1 only containers (moved from dynosam_common)

namespace dyno {

namespace internal {

template <typename Iterator, typename Predicate,
          typename = std::enable_if_t<std::is_base_of_v<
              std::forward_iterator_tag,
              typename std::iterator_traits<Iterator>::iterator_category>>>
class FilterIterator {
 public:
  using iterator_category = std::forward_iterator_tag;
  // using value_type        = typename
  // std::iterator_traits<Iterator>::value_type; using difference_type   =
  // typename std::iterator_traits<Iterator>::difference_type; using pointer =
  // typename std::iterator_traits<Iterator>::pointer; using reference         =
  // typename std::iterator_traits<Iterator>::reference;
  using value_type = typename Iterator::value_type;
  using difference_type = typename Iterator::difference_type;
  using pointer = typename Iterator::pointer;
  using reference = typename Iterator::reference;

  using const_reference = const value_type;
  using const_pointer = const pointer;

  FilterIterator() = default;

  FilterIterator(Iterator current, Iterator end, Predicate* pred)
      : current_(current), end_(end), pred_(pred) {
    satisfy();
  }

  reference operator*() { return *current_; }
  const_reference operator*() const { return *current_; }

  pointer operator->() { return std::addressof(*current_); }
  const_pointer operator->() const { return std::addressof(*current_); }

  FilterIterator& operator++() {
    ++current_;
    satisfy();
    return *this;
  }

  FilterIterator operator++(int) {
    FilterIterator tmp = *this;
    ++(*this);
    return tmp;
  }

  friend bool operator==(const FilterIterator& a, const FilterIterator& b) {
    return a.current_ == b.current_;
  }

  friend bool operator!=(const FilterIterator& a, const FilterIterator& b) {
    return !(a == b);
  }

 private:
  void satisfy() {
    while (current_ != end_ && !std::invoke(*pred_, *current_)) {
      ++current_;
    }
  }

  Iterator current_{};
  Iterator end_{};
  Predicate* pred_{nullptr};
};

/**
 * @brief Requirements and intent:
 *
 * Range:
 *  - Must be a forward-iterable range.
 *  - std::begin(range) and std::end(range) must be valid.
 *  - The iterator returned must model at least ForwardIterator.
 *  - The Range object must outlive the FilterView.
 *
 * Predicate:
 *  - Callable with the range's reference type:
 *        bool pred(reference)
 *  - Must return a value convertible to bool.
 *  - Must not invalidate the underlying range.
 *  - Should be pure (no mutation or internal state changes that
 *    break multi-pass forward iterator semantics).
 *
 * Intention:
 *  FilterView provides a lazy, non-owning filtered view over an
 *  existing range. Elements are skipped during iteration if the
 *  predicate returns false. No elements are copied or stored.
 *
 * @tparam Range
 * @tparam Predicate
 */
template <typename Range, typename Predicate>
class FilterView {
 public:
  using iterator =
      FilterIterator<decltype(std::begin(std::declval<Range&>())), Predicate>;

  using const_iterator =
      FilterIterator<decltype(std::begin(std::declval<const Range&>())),
                     Predicate>;

  template <typename... Args>
  FilterView(Range& r, Args&&... args)
      : range_(r), pred_(std::forward<Args>(args)...) {}

  FilterView(Range& r, Predicate p) : range_(r), pred_(std::move(p)) {}

  iterator begin() {
    return iterator(std::begin(range_), std::end(range_), &pred_);
  }

  iterator end() {
    return iterator(std::end(range_), std::end(range_), &pred_);
  }

  const_iterator begin() const {
    return const_iterator(std::begin(range_), std::end(range_), &pred_);
  }

  const_iterator end() const {
    return const_iterator(std::end(range_), std::end(range_), &pred_);
  }

 private:
  Range& range_;
  Predicate pred_;
};

}  // namespace internal

struct FrameRangeBase {
  FrameId start;
  FrameId end;
  //! indicates that this is the current keyframe range for the latest frame id
  //! and therefore the end value is not valid
  bool is_active = false;

  FrameRangeBase() {}
  FrameRangeBase(FrameId start_, FrameId end_, bool is_active_ = false)
      : start(start_), end(end_), is_active(is_active_) {}

  bool contains(FrameId frame_id) const;
  bool operator<(const FrameRangeBase& rhs) const { return start < rhs.start; }
};

template <typename T>
struct FrameRange : public FrameRangeBase {
  using This = FrameRange<T>;
  DYNO_POINTER_TYPEDEFS(This)

  FrameRange() {}
  FrameRange(FrameId start_, FrameId end_, const T& data_,
             bool is_active_ = false)
      : FrameRangeBase(start_, end_, is_active_), data(data_) {}

  T data;
  std::pair<FrameId, T> dataPair() const { return {start, data}; }
};

template <typename T>
class FrameRangeData {
 public:
  using This = FrameRangeData<T>;
  using FrameRangeT = FrameRange<T>;
  using FrameRangeTVector = std::set<typename FrameRangeT::Ptr>;

  const typename FrameRangeT::ConstPtr find(FrameId frame_id) const {
    typename FrameRangeT::Ptr active_range = getActiveRange();
    if (!active_range) {
      return nullptr;
    }

    // sanity check
    CHECK(active_range->is_active);
    if (active_range->contains(frame_id)) {
      return active_range;
    } else {
      CHECK_GE(ranges.size(), 1u);
      // iterate over ranges
      for (const typename FrameRangeT::Ptr& range : ranges) {
        if (range->contains(frame_id)) {
          return range;
        }
      }
    }
    return nullptr;
  }

  const typename FrameRangeT::ConstPtr startNewActiveRange(FrameId frame_id,
                                                           const T& data) {
    typename FrameRangeT::Ptr old_active_range = getActiveRange();
    auto new_range = std::make_shared<FrameRangeT>();
    new_range->start = frame_id;
    // dont set end (yet) but make active
    new_range->is_active = true;
    new_range->data = data;

    return updateRanges(new_range, old_active_range);
  }

  auto begin() { return ranges.begin(); }
  auto end() { return ranges.end(); }

  auto begin() const { return ranges.begin(); }
  auto end() const { return ranges.end(); }

  typename FrameRangeT::Ptr getActiveRange() const {
    if (!active_range) {
      // no range means no data
      CHECK_EQ(ranges.size(), 0u);
      return nullptr;
    }
    CHECK(active_range->is_active);
    return active_range;
  }

 private:
  typename FrameRangeT::Ptr updateRanges(
      typename FrameRangeT::Ptr new_range,
      typename FrameRangeT::Ptr old_active_range = nullptr) {
    CHECK_NOTNULL(new_range);
    if (old_active_range) {
      // modify existing range so that the end is the start of the next (new
      // range)
      old_active_range->end = new_range->start;
      old_active_range->is_active = false;
    }

    // ranges.push_back(new_range);
    ranges.insert(new_range);
    // set new active range
    active_range = new_range;
    return new_range;
  }

 private:
  FrameRangeTVector ranges;
  typename FrameRangeT::Ptr active_range;
};

template <typename V, typename T>
class MultiFrameRangeData {
 public:
  using This = MultiFrameRangeData<V, T>;
  using FrameRangeT = FrameRange<T>;
  using FrameRangeDataTVector = FrameRangeData<T>;

  MultiFrameRangeData() {}

  const typename FrameRangeT::ConstPtr find(V query, FrameId frame_id) const {
    if (!ranges.exists(query)) {
      return nullptr;
    }

    return ranges.at(query).find(frame_id);
  }
  const typename FrameRangeT::ConstPtr startNewActiveRange(V query,
                                                           FrameId frame_id,
                                                           const T& data) {
    if (!ranges.exists(query)) {
      ranges.insert2(query, FrameRangeDataTVector{});
    }

    return ranges.at(query).startNewActiveRange(frame_id, data);
  }

  bool exists(V query) const { return ranges.exists(query); }

  const FrameRangeDataTVector& at(V query) const {
    if (!ranges.exists(query)) {
      DYNO_THROW_MSG(std::out_of_range) << "Query " << query << " out of range";
    }

    return ranges.at(query);
  }

 private:
  gtsam::FastMap<V, FrameRangeDataTVector> ranges;
};

}  // namespace dyno

// allow convenience tuple like getters for FrameRange
namespace std {
template <typename T>
struct tuple_size<dyno::FrameRange<T>> : std::integral_constant<size_t, 2> {};

template <typename T>
struct tuple_element<0, dyno::FrameRange<T>> {
  using type = dyno::FrameId;
};

template <typename T>
struct tuple_element<1, dyno::FrameRange<T>> {
  using type = T;
};
}  // namespace std

namespace dyno {
template <size_t N, typename T>
auto get(const FrameRange<T>& p) {
  if constexpr (N == 0)
    return p.dataPair().first;
  else if constexpr (N == 1)
    return p.dataPair().second;
}
}  // namespace dyno
