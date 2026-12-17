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

#pragma once

#include <glog/logging.h>
#include <gtsam/base/FastMap.h>
#include <gtsam/base/Matrix.h>
#include <gtsam/geometry/Pose3.h>

#include <boost/optional.hpp>
#include <opencv4/opencv2/opencv.hpp>
#include <optional>
#include <string_view>
#include <type_traits>
#include <vector>

#include "dynosam_common/Cuda.hpp"
#include "dynosam_common/Exceptions.hpp"
#include "dynosam_common/Flags.hpp"  //for common glags DECLARATIONS
#include "dynosam_common/NamedId.hpp"
#include "dynosam_common/Timestamp.hpp"
#include "dynosam_common/utils/Macros.hpp"
#include "dynosam_common/utils/Numerical.hpp"

/** \mainpage C++ API documentation
 *  DynoSAM is a C++ library for Dynamic Visual SLAM.
 *
 * See:
 *  - <a href="https://acfr-rpg.github.io/DynOSAM/">DynoSAM Project Page</a>
 *  - <a href="https://github.com/ACFR-RPG/DynOSAM">Github</a>
 *
 */

namespace dyno {

template <typename T>
struct traits;

template <typename T>
std::string to_string(const T& t);

static constexpr auto NaN = std::numeric_limits<double>::quiet_NaN();

// Timestamp (dynosam_common/Timestamp.hpp): exact integer nanoseconds. Build
// one from a double only at a boundary (Timestamp::fromSeconds) and take
// seconds() for maths on time differences (dt).

/// @brief Row vector of Timestamps (e.g. IMU stamps, column-aligned with the
/// ImuAccGyrs matrix). Needs Eigen::NumTraits<Timestamp>, below.
using Timestamps = Eigen::Matrix<Timestamp, 1, Eigen::Dynamic>;
constexpr static Timestamp InvalidTimestamp{};

// Ids are strongly typed (NamedId): a FrameId, ObjectId and TrackletId cannot
// be mixed with each other, and convert to and from their underlying number
// only explicitly (FrameId(3), static_cast<size_t>(k)).

/// @brief Discrete object id, j.
using ObjectId = NamedId<struct ObjectIdTag, int>;
using ObjectIds = std::vector<ObjectId>;

/// @brief Discrete time-step k.
using FrameId = NamedId<struct FrameIdTag, std::size_t>;
using FrameIds = std::vector<FrameId>;

using Depth = double;
using Depths = std::vector<double>;

/// @brief Unique tracklet/landmark id, i. (long int: int could be only 16
/// bits)
using TrackletId = NamedId<struct TrackletIdTag, long int>;
using TrackletIds = std::vector<TrackletId>;
/// @brief Tracklet id of an invalid landmark/feature
constexpr static TrackletId InvalidTrackletId{-1};

using BearingVectors =
    std::vector<gtsam::Vector3, Eigen::aligned_allocator<gtsam::Vector3>>;

/// \brief Eigen aligned std::vector.
template <typename VALUE_T>
using AlignedVector = std::vector<VALUE_T, Eigen::aligned_allocator<VALUE_T>>;

/// \brief Eigen aligned std::map.
template <typename KEY_T, typename VALUE_T>
using AlignedMap =
    std::map<KEY_T, VALUE_T, std::less<KEY_T>,
             Eigen::aligned_allocator<std::pair<const KEY_T, VALUE_T>>>;

/// \brief Eigen aligned std::set.
template <typename VALUE_T>
using AlignedSet = std::set<VALUE_T, Eigen::aligned_allocator<VALUE_T>>;

using Landmark = gtsam::Point3;
using Landmarks = gtsam::Point3Vector;  //! Vector of Landmarks using gtsam's
                                        //! definition for allocation
// using LandmarkMap = gtsam::FastMap<TrackletId, Landmark>;

using OpticalFlow =
    gtsam::Point2;  //! Observed optical flow vector (ordered x, y)

using Keypoint = gtsam::Point2;
using Keypoints = gtsam::Point2Vector;  //! Vector of 2D keypoints using gtsam's
                                        //! definition for allocation

using KeypointCV = cv::KeyPoint;
using KeypointsCV = std::vector<KeypointCV>;

using Motion3 = gtsam::Pose3;
using MotionMap =
    gtsam::FastMap<TrackletId,
                   Motion3>;  //! Map of tracklet ids to Motion3 (gtsam::Pose3)

/// @brief Map of FrameIds (k) to Timestamps
using FrameIdTimestampMap = gtsam::FastMap<FrameId, Timestamp>;

/// @brief Alias to a map of object ids to a vector of tracklet/point pairs
using TrackedPointsPerObject =
    gtsam::FastMap<ObjectId, std::vector<std::pair<TrackletId, gtsam::Point3>>>;

// T is expected to have (at least) bitwise | (OR) support
template <typename T>
class Flags {
 public:
  using Storage = std::underlying_type_t<T>;

  Flags() : bits_(0) {}
  explicit Flags(T value) : bits_(static_cast<Storage>(value)) {}

  Flags& set(T value) {
    bits_ |= static_cast<Storage>(value);
    return *this;
  }

  bool has(T value) const { return (bits_ & static_cast<Storage>(value)) != 0; }

  bool hasAll(T value) const {
    return (bits_ & static_cast<Storage>(value)) == static_cast<Storage>(value);
  }

  bool hasAny(T value) const {
    return has(value);  // same logic
  }

  bool operator==(const Flags& other) const { return bits_ == other.bits_; }

  bool operator==(const T& value) const { return has(value); }

  bool operator!=(const Flags& other) const { return !(*this == other); }

  bool operator!=(const T& value) const { return !(*this == value); }

  Flags& operator=(const T& value) {
    bits_ = static_cast<Storage>(value);
    return *this;
  }

  Storage raw() const { return bits_; }

 private:
  Storage bits_;
};

/**
 * @brief Get demangled class name
 *
 * @param name
 * @return std::string
 */
std::string demangle(const char* name);

/**
 * @brief Get demangled class name of type T from an instance
 * @tparam T
 * @param t
 * @return std::string
 */
template <class T>
std::string type_name(const T& t) {
  return demangle(typeid(t).name());
}

/**
 * @brief Get a demangled class name of type T from a templated type
 *
 * @tparam T
 * @return std::string
 */
template <class T>
std::string type_name() {
  return demangle(typeid(T).name());
}

//! Expected label for the background in a semantic or motion mask
constexpr static ObjectId background_label{0};
// TODO: really should use this class a lot more but was only recently
// introduced (~April 2026)
//  ie in the object frame generic map raher than using nested maps!
struct TemporalObjectId {
  FrameId frame_id;
  ObjectId object_id;

  TemporalObjectId() : frame_id(0), object_id(background_label) {}

  explicit TemporalObjectId(FrameId fi = FrameId(0),
                            ObjectId oi = background_label)
      : frame_id(fi), object_id(oi) {}

  inline FrameId frameId() const noexcept { return frame_id; }
  inline ObjectId objectId() const noexcept { return object_id; }

  bool isBackground() const { return object_id == background_label; }

  bool operator==(const TemporalObjectId& other) const noexcept {
    return object_id == other.object_id && frame_id == other.frame_id;
  }

  /// @brief Comparator that orders primarily by frame id
  struct FrameOrderedComparator {
    bool operator()(const TemporalObjectId& a,
                    const TemporalObjectId& b) const noexcept {
      return std::tie(a.frame_id, a.object_id) <
             std::tie(b.frame_id, b.object_id);
    }
  };

  /// @brief Comparator that orders primarily by object id
  struct ObjectOrderedComparator {
    bool operator()(const TemporalObjectId& a,
                    const TemporalObjectId& b) const noexcept {
      return std::tie(a.object_id, a.frame_id) <
             std::tie(b.object_id, b.frame_id);
    }
  };

  /// @brief Frame ordered comparison
  /// @param other
  /// @return
  bool operator<(const TemporalObjectId& other) const noexcept {
    return FrameOrderedComparator()(*this, other);
  }

  friend std::ostream& operator<<(std::ostream& os, const TemporalObjectId& t) {
    os << "[frame id: " << t.frame_id << " ";
    os << "object id: " << t.object_id << "]";
    return os;
  }
};

struct KeypointIdentifier {
  FrameId frame;
  TrackletId id;
  ObjectId object;

  explicit KeypointIdentifier(FrameId fi = FrameId(0),
                              TrackletId ti = TrackletId(0),
                              ObjectId o = background_label)
      : frame(fi), id(ti), object(o) {}

  inline FrameId frameId() const noexcept { return frame; }
  inline TrackletId trackletId() const noexcept { return id; }
  inline ObjectId objectId() const noexcept { return object; }

  inline dyno::TemporalObjectId temoralObjectIdentifier() const noexcept {
    return dyno::TemporalObjectId(frame, object);
  }

  bool operator==(const KeypointIdentifier& other) const noexcept {
    return id == other.id && frame == other.frame && object == other.object;
  }

  bool operator<(const KeypointIdentifier& other) const noexcept {
    return std::tie(id, frame, object) <
           std::tie(other.id, other.frame, other.object);
  }

  friend std::ostream& operator<<(std::ostream& os,
                                  const KeypointIdentifier& t) {
    os << "[ frame id: " << t.frame << " ";
    os << "tracklet id: " << t.id << " ";
    os << "object id: " << t.object << " ]";
    return os;
  }
};

enum KeyPointType { STATIC, DYNAMIC };

enum ReferenceFrame { GLOBAL, LOCAL, OBJECT };

/**
 * @brief Estimate with a reference frame and operator casting
 *
 * If the estimate E should be const, template on const E
 * If estimate E should be a reference, can template on E&
 *
 * @tparam E
 */
template <typename E>
struct ReferenceFrameValue {
  using Estimate = E;
  using This = ReferenceFrameValue<E>;

  using ConstEstimate =
      std::add_const_t<Estimate>;  //!	Const qualification of M. Regardless
                                   //! whether M is aleady const qualified.

  Estimate estimate_;
  ReferenceFrame frame_;

  ReferenceFrameValue() {}
  ReferenceFrameValue(ConstEstimate& estimate, ReferenceFrame frame)
      : estimate_(estimate), frame_(frame) {}

  const Estimate* operator->() const { return &estimate_; }
  const Estimate* operator->() { return &estimate_; }

  operator Estimate&() { return estimate_; }
  operator const Estimate&() const { return estimate_; }
  operator const ReferenceFrame&() const { return frame_; }

  const ReferenceFrame& frame() const { return frame_; }
  const Estimate& estimate() const { return estimate_; }
  Estimate& estimate() { return estimate_; }

  friend std::ostream& operator<<(std::ostream& os, const This& t) {
    os << type_name<Estimate>() << ": " << t.estimate() << "\n";
    os << "frame: " << dyno::to_string(t.frame()) << "\n";
    return os;
  }

  bool operator==(const This& other) const {
    return gtsam::traits<Estimate>::Equals(estimate_, other.estimate_) &&
           frame_ == other.frame_;
  }
};

/**
 * @brief Struct representing the "Heavy" three-indexed notation represeting
 * rigid-body motion used by Chirikjian et. al in "Pose Changes From a Different
 * Point of View"
 *
 * @tparam E
 */
template <typename E>
struct HeavyReferenceFrameValue : public ReferenceFrameValue<E> {
  using This = HeavyReferenceFrameValue<E>;
  using Base = ReferenceFrameValue<E>;
  using ConstEstimate = typename Base::ConstEstimate;
  using Estimate = typename Base::Estimate;

  HeavyReferenceFrameValue() {}
  HeavyReferenceFrameValue(ConstEstimate& estimate, ReferenceFrame frame,
                           FrameId from, FrameId to)
      : Base(estimate, frame), from_(from), to_(to) {}

  inline FrameId from() const { return from_; }
  inline FrameId to() const { return to_; }
  inline const ReferenceFrame& origin() const { return Base::frame_; }

  bool operator==(const This& other) const {
    return Base::operator==(other) && from_ == other.from_ && to_ == other.to_;
  }

 protected:
  FrameId from_{0};
  FrameId to_{0};
};

// TODO: get rid of style (we can just determine this from the from and to
// frame!!!)
enum MotionRepresentationStyle {
  F2F,  // frame-to-frame
  KF    // keyframe representation of motion
};

template <typename E>
class MotionReferenceFrame : public HeavyReferenceFrameValue<E> {
 public:
  using This = MotionReferenceFrame<E>;
  using Base = HeavyReferenceFrameValue<E>;
  using ConstEstimate = typename Base::ConstEstimate;
  using Estimate = typename Base::Estimate;

  using Style = MotionRepresentationStyle;

  MotionRepresentationStyle style_;
  inline const MotionRepresentationStyle& style() const { return style_; }

  MotionReferenceFrame() {}
  MotionReferenceFrame(ConstEstimate& estimate, const Style& style,
                       ReferenceFrame frame, FrameId from, FrameId to)
      : Base(estimate, frame, from, to), style_(style) {
    validate();
  }

  /// @brief Constructor overload where we infer the style
  /// @param estimate
  /// @param frame
  /// @param from
  /// @param to
  MotionReferenceFrame(ConstEstimate& estimate, ReferenceFrame frame,
                       FrameId from, FrameId to)
      : MotionReferenceFrame(estimate, inferStyle(from, to), frame, from, to) {}

  friend std::ostream& operator<<(std::ostream& os, const This& t) {
    os << static_cast<const Base&>(t);
    os << "from: " << t.from() << "\n";
    os << "to: " << t.to() << "\n";
    os << "style : " << dyno::to_string(t.style()) << "\n";
    return os;
  }

  bool operator==(const This& other) const {
    return Base::operator==(other) && style_ == other.style_;
  }

 private:
  void validate() {
    if (this->from() > this->to()) {
      DYNO_THROW_MSG(DynosamException) << "From frame cannot be greater than "
                                          "To frame in MotionReferenceFrame: "
                                       << *this;
    }

    // if frames are the same and we represent a motion, the motion should be
    // Identity!! this should hold in every case!
    const bool is_same = this->from() == this->to();
    if (is_same) {
      checkAndThrow(gtsam::traits<E>::Equals(
                        this->estimate(), gtsam::traits<E>::Identity(), 1e-4),
                    "MotionReferenceFrame from == to (" +
                        dyno::to_string(this->from()) +
                        "), but estimate is not Identity!");
    }

    if (style() == Style::F2F) {
      const bool is_consecutive = this->from() == (this->to() - 1);
      bool acceptable_frames = is_consecutive || is_same;
      if (!acceptable_frames) {
        DYNO_THROW_MSG(DynosamException)
            << "MotionReferenceFrame marked with F2F style but frames are "
               "incompatible: "
            << *this;
      }
    }
  }

  static Style inferStyle(FrameId from, FrameId to) {
    if (to == from || to == from + 1) {
      return Style::F2F;
    } else {
      return Style::KF;
    }
  }
};

template <typename VALUE>
class GenericValueTrack {
 public:
  using Value = VALUE;
  using This = GenericValueTrack<Value>;

  // Constexpr value used for the frame_id when it is NA (not applicable)
  // this may be the case when the GenericValueTrack object represents a
  // time-invariant value (e.g a static point) and the value of the frame_id is
  // therefore meaingless NOTE:this is possibly dangerous if we are not careful
  // with casting (e.g. int to FrameId) since the overflow coulld land us at a
  // meaningless frame
  static constexpr FrameId MeaninglessFrame{
      std::numeric_limits<std::size_t>::max()};

  // for IO
  GenericValueTrack() {}

  // not we will have implicit casting of all other frame_ids to int here which
  // could be dangerous
  GenericValueTrack(const Value& value, FrameId frame_id, Timestamp timestamp,
                    TrackletId tracklet_id, ObjectId label,
                    ReferenceFrame reference_frame)
      : value_(value, reference_frame),
        frame_id_(frame_id),
        timestamp_(timestamp),
        tracklet_id_(tracklet_id),
        label_(label) {}

  virtual ~GenericValueTrack() = default;

  /**
   * @brief Allows the casting of the internal value type to another using
   * static casting.
   *
   * This allows sub measurements to be extracted if T has explict cast
   * operators. e.g. struct Foo { operator Bar&(); }
   *
   * we can use as type to construct a GenericValueTrack<Bar> from
   * GenericValueTrack<Foo>: GenericValueTrack<Foo> foo(...);
   * GenericValueTrack<Bar> bar = foo.asType<Bar>();
   *
   * This will copy over all the meta-data (e.g. frame id, label etc) but
   * replace the value with the cast Boo type. This is only possible since Foo
   * contains an operator for Bar, allowing static casting to work.
   *
   * This function exists to allow nested data-types for VALUE to be used, where
   * each sub-value can be extracted using asType(), as long as the casting
   * operating works.
   *
   * @tparam U
   * @return GenericValueTrack<U>
   */
  template <typename U>
  GenericValueTrack<U> asType() const {
    const U& new_measurement = static_cast<const U&>(this->value());
    return GenericValueTrack<U>(new_measurement, this->frameId(),
                                this->timestamp(), this->trackletId(),
                                this->objectId(), this->referenceFrame());
  }

  /**
   * @brief Get value. Const version.
   *
   * @return const Value&
   */
  const Value& value() const { return value_; }

  /**
   * @brief Get value. Reference version.
   *
   * @return Value&
   */
  Value& value() { return value_; }

  /**
   * @brief Get tracklet id (i) for this status.
   *
   * @return TrackletId
   */
  TrackletId trackletId() const { return tracklet_id_; }

  /**
   * @brief Get object id (j) for this status.
   *
   * @return ObjectId
   */
  ObjectId objectId() const { return label_; }

  /**
   * @brief Get frame id (k) for this status.
   *
   * @return FrameId
   */
  FrameId frameId() const { return frame_id_; }

  /**
   * @brief Get timestamp for this status
   *
   * @return Timestamp
   */
  Timestamp timestamp() const { return timestamp_; }

  /**
   * @brief Get the reference frame the value is in. Const version.
   *
   * @return const ReferenceFrame&
   */
  const ReferenceFrame& referenceFrame() const { return value_; }

  /**
   * @brief Get the reference frame the value is in.
   *
   * @return ReferenceFrame&
   */
  ReferenceFrame& referenceFrame() { return value_; }

  /**
   * @brief Get the full reference frame and value.
   *
   * @return ReferenceFrameValue<Value>&
   */
  ReferenceFrameValue<Value>& referenceFrameValue() { return value_; }

  /**
   * @brief Get the full reference frame and value. Const version.
   *
   * @return const ReferenceFrameValue<Value>&
   */
  const ReferenceFrameValue<Value>& referenceFrameValue() const {
    return value_;
  }

  bool operator==(const This& other) const {
    return gtsam::traits<Value>::Equals(this->value(), other.value()) &&
           frame_id_ == other.frame_id_ && tracklet_id_ == other.tracklet_id_ &&
           label_ == other.label_ &&
           this->referenceFrame() == other.referenceFrame();
  }

  friend std::ostream& operator<<(std::ostream& os, const This& t) {
    os << type_name<Value>() << ": " << t.value() << "\n";
    os << "frame id: " << t.frameId() << "\n";
    os << "tracklet id: " << t.trackletId() << "\n";
    os << "object id: " << t.objectId() << "\n";
    return os;
  }

  /**
   * @brief Returns true if the object lavel is equal to dyno::background_label.
   *
   * @return true
   * @return false
   */
  inline bool isStatic() const { return label_ == background_label; }

  /**
   * @brief Returns true if frame_id is equal to MeaninglessFrame (e.g.
   * std::numeric_limits<FrameId>::quiet_NaN) and should indicatate that the
   * value represented by this GenericValueTrack is time-invariant, e.g. for a
   * static point which does not change overtime.
   * @return true
   * @return false
   */
  inline bool isTimeInvariant() const { return frame_id_ == MeaninglessFrame; }

 protected:
  ReferenceFrameValue<Value> value_;
  FrameId frame_id_;
  Timestamp timestamp_;
  TrackletId tracklet_id_;
  ObjectId label_;  //! Will be 0 if background
};

/// @brief Check if derived DERIVEDSTATUS us in factor derived from
/// Status<Value>
/// @tparam DERIVEDSTATUS derived type
/// @tparam VALUE expected value to templated base Status on
template <typename DERIVEDSTATUS, typename VALUE>
inline constexpr bool IsDerivedGenericValueTrack =
    std::is_base_of_v<GenericValueTrack<VALUE>, DERIVEDSTATUS>;

template <class DERIVEDSTATUS, typename VALUE = typename DERIVEDSTATUS::Value>
struct IsStatus {
  static_assert(IsDerivedGenericValueTrack<DERIVEDSTATUS, VALUE>,
                "DERIVEDSTATUS does not derive from Status<Value>");
  using type = DERIVEDSTATUS;
  using value = VALUE;
};

template <typename DERIVEDSTATUS,
          typename VALUE = typename DERIVEDSTATUS::Value>
class GenericTrackedStatusVector : public std::vector<DERIVEDSTATUS> {
 public:
  // check if the DERIVEDSTATUS meets requirements
  // and alias to the value type of the status
  using Value = typename IsStatus<DERIVEDSTATUS, VALUE>::value;
  using This = GenericTrackedStatusVector<DERIVEDSTATUS, VALUE>;

  using Base = std::vector<DERIVEDSTATUS>;
  using Base::Base;

  // for IO
  GenericTrackedStatusVector() {}

  /** Conversion to a standard STL container */
  operator std::vector<DERIVEDSTATUS>() const {
    return std::vector<DERIVEDSTATUS>(this->begin(), this->end());
  }

  This& operator+=(const GenericTrackedStatusVector& rhs) {
    this->insert(this->end(), rhs.begin(), rhs.end());
    return *this;
  }
};

/**
 * @brief Map of key to an estimate containting a reference frame
 *
 * @tparam Key
 * @tparam Estimate
 */
template <typename Key, typename Estimate>
using EstimateMap = gtsam::FastMap<Key, ReferenceFrameValue<Estimate>>;

/// @brief Map of key to a MotionReferenceFrame. Used specifically for motions.
/// @tparam Key
/// @tparam Estimate
template <typename Key, typename Estimate>
using MotionReferenceEstimateMap =
    gtsam::FastMap<Key, MotionReferenceFrame<Estimate>>;

/// @brief Map of object id's to MotionReferenceFrame with Motion3
using MotionEstimateMap = MotionReferenceEstimateMap<ObjectId, Motion3>;

/// @brief Alias of a MotionReferenceFrame using Motion3 (Pose3)
using Motion3ReferenceFrame = MotionReferenceFrame<Motion3>;

/// @brief Map of object id's to gtsam::Pose3
using PoseEstimateMap = gtsam::FastMap<ObjectId, gtsam::Pose3>;

// TODO: outer layer should be a unorderd map!
// TODO: should be more generic than encoding a FrameId!
template <typename VALUE, typename KEY>
class GenericObjectCentricMap
    : public gtsam::FastMap<ObjectId, gtsam::FastMap<KEY, VALUE>> {
 public:
  using Base = gtsam::FastMap<ObjectId, gtsam::FastMap<KEY, VALUE>>;
  using NestedBase = gtsam::FastMap<KEY, VALUE>;

  using This = GenericObjectCentricMap<VALUE, KEY>;
  using Value = VALUE;
  using Key = KEY;

  using Base::at;
  using Base::Base;  // all the stl map stuff
  using Base::exists;
  using Base::insert2;

  /** Conversion to a gtsam::FastMap container */
  operator Base() const { return Base(this->begin(), this->end()); }

  operator typename Base::Base() const {
    return typename Base::Base(this->begin(), this->end());
  }

  /**
   * @brief Handy insert function allowing direct insertion to the nested map
   * structure.
   *
   * @param object_id
   * @param key
   * @param value
   * @return true
   * @return false
   */
  bool insert22(ObjectId object_id, Key key, const Value& value) {
    if (!this->exists(object_id)) {
      this->insert2(object_id, NestedBase{});
    }

    NestedBase& frame_map = this->at(object_id);
    return frame_map.insert2(key, value);
  }

  bool exists(ObjectId object_id, Key key) const {
    static size_t out_of_range_flag;
    return existsImpl(object_id, key, out_of_range_flag);
  }

  const Value& at(ObjectId object_id, Key key) const {
    return atImpl<const This, const Value&>(this, object_id, key);
  }

  Value& at(ObjectId object_id, Key key) {
    return atImpl<This, Value&>(const_cast<This*>(this), object_id, key);
  }

  // wont update key if exists?
  This& operator+=(const This& rhs) {
    for (const auto& [key, value] : rhs) {
      this->operator[](key).insert(value.begin(), value.end());
    }
    return *this;
  }

  ObjectIds gatherInvolvedObjects() const {
    ObjectIds object_ids;
    object_ids.reserve(this->size());
    for (const auto& [object_id, _] : *this) {
      object_ids.emplace_back(object_id);
    }
    return object_ids;
  }

 private:
  template <typename Container, typename Return>
  static Return atImpl(Container* container, ObjectId object_id, Key key) {
    size_t out_of_range_flag;
    const bool result =
        container->existsImpl(object_id, key, out_of_range_flag);
    if (result) {
      CHECK_EQ(out_of_range_flag, 2u);
      return container->at(object_id).at(key);
    } else {
      std::stringstream ss;
      ss << "Index out of range: "
         << ((out_of_range_flag == 0) ? " object id " : " frame id")
         << " missing. Full query - (object id " << object_id << ", frame id "
         << key << ").";
      throw std::out_of_range(ss.str());
    }
  }

  /**
   * @brief Helper function to determine if the query exists.
   * Operates like a regular exists function but also sets out_of_range_flag
   * to indicate which query (object_id or frame_id) is out of range:
   * out_of_range_flag = 0, object_id out of range
   * out_of_range_flag = 1, frame_id out of range
   * out_of_range_flag = 2 both queries exist and the function should return
   * true
   *
   * @param object_id
   * @param key
   * @param out_of_range_flag
   * @return true
   * @return false
   */
  bool existsImpl(ObjectId object_id, Key key,
                  size_t& out_of_range_flag) const {
    if (!this->exists(object_id)) {
      out_of_range_flag = 0;
      return false;
    }

    const auto& frame_map = this->at(object_id);
    if (!frame_map.exists(key)) {
      out_of_range_flag = 1;
      return false;
    } else {
      out_of_range_flag = 2;
      return true;
    }
  }
};

/**
 * @brief Generic mapping of Object Id to FrameId to VALUE within a nested
 * gtsam::FastMap structure. This is a common datastrcture used to
 * store temporal information about each object.
 *
 * We call it ObjectCentric map as we order by ObjectId first.
 *
 * @tparam VALUE Value type to be stored
 */
template <typename VALUE>
class TemporalObjectCentricMap
    : public GenericObjectCentricMap<VALUE, FrameId> {
 public:
  using Base = GenericObjectCentricMap<VALUE, FrameId>;
  using NestedBase = typename Base::NestedBase;
  using EstimateMap = gtsam::FastMap<ObjectId, VALUE>;

  using This = TemporalObjectCentricMap<VALUE>;
  using Value = VALUE;

  /** Conversion to a gtsam::FastMap container */
  operator Base() const { return Base(this->begin(), this->end()); }

  operator typename Base::Base() const {
    return typename Base::Base(this->begin(), this->end());
  }

  // construct from an estimate map
  bool insert2(FrameId frame_id, const EstimateMap& estimate_map) {
    bool result = true;
    for (const auto& [object_id, estimate_value] : estimate_map) {
      result &= this->insert22(object_id, frame_id, estimate_value);
    }
    return result;
  }

  /**
   * @brief Collect all objects that appear in the query frame, as well as their
   * value.
   *
   * @param frame_id FrameId
   * @return gtsam::FastMap<ObjectId, Value>
   */
  gtsam::FastMap<ObjectId, Value> collectByFrame(FrameId frame_id) const {
    return this->toEstimateMap(frame_id);
  }

  EstimateMap toEstimateMap(FrameId frame_id) const {
    EstimateMap object_map;
    for (const auto& [object_id, frame_map] : *this) {
      if (frame_map.exists(frame_id)) {
        object_map.insert2(object_id, frame_map.at(frame_id));
      }
    }
    return object_map;
  }

  // maybe slow!!
  // TODO: maybe remove and cache frames somewhere else if necessary!!!
  FrameIds getInvovledFrameIds() const {
    FrameIds frame_ids;
    for (const auto& [_, frame_map] : *this) {
      for (const auto& [frame_id, _] : frame_map) {
        frame_ids.push_back(frame_id);
      }
    }
    return frame_ids;
  }
};

/// @brief Map of object poses per object per frame
using ObjectPoseMap = TemporalObjectCentricMap<gtsam::Pose3>;
/// @brief Map of object motions per object per frame
using ObjectMotionMap = TemporalObjectCentricMap<Motion3ReferenceFrame>;

// Optional string that can be modified directly (similar to old-stype
// boost::optional) to access the mutable reference the internal string must be
// accessed with get()
//  e.g. optional->get() = "updated string value";
// This is to overcome the fact that the stdlib does not support
// std::optional<T&> directly
using OptionalString = std::optional<std::reference_wrapper<std::string>>;

// template <typename T>
// std::string to_string(const T& t) {
//     std::ostringstream t;
//     oss << value;
//     return oss.str();
// }

template <typename Input, typename Output>
bool convert(const Input&, Output&);

// TODO: adds delimiter at end of string too!
template <class Container>
inline std::string container_to_string(const Container& container,
                                       const std::string& delimiter = " ") {
  std::stringstream ss;
  for (const auto& c : container) {
    ss << c << delimiter;
  }
  return ss.str();
}

inline std::string info_string(FrameId frame_id, const ObjectIds& object_ids) {
  return "j={" + container_to_string(object_ids) +
         "}, k=" + dyno::to_string(frame_id);
}

inline std::string info_string(FrameId frame_id, ObjectId object_id) {
  return "j= " + dyno::to_string(object_id) +
         ", k=" + dyno::to_string(frame_id);
}

// template<typename T>
// struct io_traits {

//   //T must be inside dyno namespace to work
//   static std::string ToString(const T& t, const std::string& s = "") {
//     using std::to_string;
//     // This calls std::to_string if std::to_string is defined;
//     // Otherwise it uses ADL to find the correct to_string function
//     const std::string repr = to_string(t);

//     if(s.empty()) return repr;
//     else return s + " " + repr;
//   }

//   static void Print(const T& t, const std::string& s = "") {
//     const std::string str = ToString(t, s);
//     std::cout << str << std::endl;
//   }

// };

// template<typename T>
// struct traits : public io_traits<T> {};

}  // namespace dyno

namespace std {
template <typename T>
struct underlying_type<dyno::Flags<T>> {
  using type = typename dyno::Flags<T>::Storage;
};

template <>
struct hash<dyno::KeypointIdentifier> {
  std::size_t operator()(const dyno::KeypointIdentifier& id) const {
    return dyno::hashTriplet(id.frameId(), id.trackletId(), id.objectId());
  }
};

template <>
struct hash<dyno::TemporalObjectId> {
  std::size_t operator()(const dyno::TemporalObjectId& id) const {
    return dyno::hashPair(std::make_pair(id.frame_id, id.object_id));
  }
};

}  // namespace std

#include "dynosam_common/SensorModels.hpp"
#include "dynosam_common/Types-inl.hpp"

namespace Eigen {
/**
 * @brief Lets Timestamp be the scalar of an Eigen matrix (dyno::Timestamps).
 *
 * Only storage, indexing, resizing, block copies and printing are meant to be
 * used: Timestamp has no multiplication by a Timestamp, so Eigen linear
 * algebra on Timestamps does not compile (as intended). highest()/lowest()
 * are given explicitly because the generic ones use std::numeric_limits, which
 * would silently return Timestamp() (0).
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
