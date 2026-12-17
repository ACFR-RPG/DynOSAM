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

#include <pcl/point_types.h>

#include <functional>
#include <string>

#include "dynosam/common/SensorModels.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_common/viz/Colour.hpp"
#include "dynosam_core/PointCloudProcess.hpp"

// DynoSAM 1 point-cloud helpers for LandmarkStatus (moved from dynosam_core)

namespace dyno {

template <>
inline bool convert(const LandmarkStatus& status, pcl::PointXYZRGB& point) {
  const gtsam::Point3 lmk = status.value();
  const ObjectId object_id = status.objectId();
  if (status.isStatic()) {
    point =
        pcl::PointXYZRGB(static_cast<float>(lmk(0)), static_cast<float>(lmk(1)),
                         static_cast<float>(lmk(2)), 0, 0, 0);
  } else {
    // has to recalculate this every time!!
    const Color colour = Color::uniqueObjectId(object_id);
    point = pcl::PointXYZRGB(
        static_cast<float>(lmk(0)), static_cast<float>(lmk(1)),
        static_cast<float>(lmk(2)), static_cast<std::uint8_t>(colour.r),
        static_cast<std::uint8_t>(colour.g),
        static_cast<std::uint8_t>(colour.b));
  }
  return true;
}

template <typename Value, typename Point>
void convert_pcl(const GenericTrackedStatusVector<Value>& status_vector,
                 pcl::PointCloud<Point>& cloud) {
  for (const auto& value : status_vector) {
    Point point;
    // call the status type to the point type explicitly
    // allows any type w
    convert(value, point);
    cloud.push_back(point);
  }
}

template <typename Point>
void convert(const StatusLandmarkVector& status_vector,
             pcl::PointCloud<Point>& cloud) {
  convert_pcl(status_vector, cloud);
}

/**
 * @brief Save a StatusLandmarkVector to file as a .pcd.
 *
 * @param landmarks const StatusLandmarkVector&
 * @param filepath const std::string& Full file path.
 */
void saveAsPointCloud(const StatusLandmarkVector& landmarks,
                      const std::string& filepath);

/**
 * @brief This function goes through the input 3D landmarks and group them into
 * point clusters based on their object labels these 3D landmarks.
 *
 * @param landmarks const StatusLandmarkVector&
 * @param colour_generator std::function<Color(ObjectId)> functional colour
 * generator based on the object id. Defaults to Color::uniqueId.
 * @param point_cb std::function<void(const pcl::PointXYZRGB&, ObjectId)>
 * callback for each created PCL point. Default is nullptr
 * @return CloudPerObject XYZRGB point cloud per obect in the world frame
 */
CloudPerObject groupObjectCloud(
    const StatusLandmarkVector& landmarks,
    std::function<Color(ObjectId)> colour_generator = Color::uniqueObjectId,
    std::function<void(const pcl::PointXYZRGB&, ObjectId)> point_cb = nullptr);

/**
 * @brief Overload of groupObjectCloud.
 *
 * @param landmarks const StatusLandmarkVector&
 * @param point_cb std::function<void(const pcl::PointXYZRGB&, ObjectId)>
 * @return CloudPerObject
 */
inline CloudPerObject groupObjectCloud(
    const StatusLandmarkVector& landmarks,
    std::function<void(const pcl::PointXYZRGB&, ObjectId)> point_cb) {
  return groupObjectCloud(landmarks, Color::uniqueObjectId, point_cb);
}

/**
 * @brief Overload of groupObjectCloud.
 *
 * @param landmarks const StatusLandmarkVector&
 * @param colour_generator std::function<Color(ObjectId)>
 * @return CloudPerObject
 */
inline CloudPerObject groupObjectCloud(
    const StatusLandmarkVector& landmarks,
    std::function<Color(ObjectId)> colour_generator) {
  return groupObjectCloud(landmarks, colour_generator, nullptr);
}

}  // namespace dyno
