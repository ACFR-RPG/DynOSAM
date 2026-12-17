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

#include <gtsam/geometry/Pose3.h>

#include <utility>
#include <vector>

#include "dynosam_common/Types.hpp"

// DynoSAM 1 only types (moved from dynosam_common)

namespace dyno {

enum KeyPointType { STATIC, DYNAMIC };

using BearingVectors =
    std::vector<gtsam::Vector3, Eigen::aligned_allocator<gtsam::Vector3>>;

/// @brief Alias to a map of object ids to a vector of tracklet/point pairs
using TrackedPointsPerObject =
    gtsam::FastMap<ObjectId, std::vector<std::pair<TrackletId, gtsam::Point3>>>;

/**
 * @brief Map of key to an estimate containting a reference frame
 *
 * @tparam Key
 * @tparam Estimate
 */
template <typename Key, typename Estimate>
using EstimateMap = gtsam::FastMap<Key, ReferenceFrameValue<Estimate>>;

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

}  // namespace dyno
