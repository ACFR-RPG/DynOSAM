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

#include "dynosam/common/PointCloudProcess.hpp"

#include <pcl/io/pcd_io.h>  //for dynamic map IO

#include <filesystem>

namespace dyno {

namespace fs = std::filesystem;

namespace {
fs::path ensurePcdExtension(const std::string& input) {
  fs::path p(input);

  if (p.extension() != ".pcd") {
    p.replace_extension(".pcd");
  }

  return p;
}

}  // namespace

void saveAsPointCloud(const StatusLandmarkVector& landmarks,
                      const std::string& filepath) {
  pcl::PointCloud<pcl::PointXYZRGB> object_map_cloud;
  convert(landmarks, object_map_cloud);

  std::string file_path_pcd = ensurePcdExtension(filepath);
  pcl::io::savePCDFileASCII(file_path_pcd, object_map_cloud);
}

CloudPerObject groupObjectCloud(
    const StatusLandmarkVector& landmarks,
    std::function<Color(ObjectId)> colour_generator,
    std::function<void(const pcl::PointXYZRGB&, ObjectId)> point_cb) {
  CHECK(colour_generator);
  CloudPerObject clouds_per_obj;

  for (const auto& status_estimate : landmarks) {
    Landmark lmk_world = status_estimate.value();
    const ObjectId object_id = status_estimate.objectId();

    // TODO: use convert in header!!
    pcl::PointXYZRGB pt;
    if (status_estimate.isStatic()) {
      // publish static lmk's as white
      pt = pcl::PointXYZRGB(lmk_world(0), lmk_world(1), lmk_world(2), 0, 0, 0);
    } else {
      // NOTE(jesse): colour generator not ysed?
      const cv::Scalar colour = Color::uniqueObjectId(object_id);
      pt = pcl::PointXYZRGB(lmk_world(0), lmk_world(1), lmk_world(2), colour(0),
                            colour(1), colour(2));
    }

    if (point_cb) point_cb(pt, object_id);

    clouds_per_obj[object_id].push_back(pt);
  }

  return clouds_per_obj;
}

}  // namespace dyno
