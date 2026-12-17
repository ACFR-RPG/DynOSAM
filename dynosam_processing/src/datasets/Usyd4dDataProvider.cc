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

#include "dynosam_processing/datasets/Usyd4dDataProvider.hpp"

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <yaml-cpp/yaml.h>

#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "dynosam_common/utils/CsvParser.hpp"
#include "dynosam_common/utils/FileSystem.hpp"
#include "dynosam_cv/CvUtils.hpp"
#include "dynosam_processing/DataReaderUtils.hpp"
#include "dynosam_sensors/CameraParams.hpp"
#include "dynosam_sensors/ImuMeasurements.hpp"

DEFINE_string(usyd4d_object_ids, "",
              "USYD-4D: comma-separated object ids (object_ids.csv) to give "
              "ground truth for. Empty = all objects in object_pose.csv.");

// defined in DataProviderFactory.cc; ground truth is aligned to this frame
DECLARE_int32(starting_frame);

DEFINE_bool(usyd4d_use_imu, true,
            "USYD-4D: give IMU data to the pipeline (false = visual only, "
            "for testing).");

namespace dyno {

namespace {

using StampNs = std::int64_t;

// Images, poses and IMU are named/stamped in integer nanoseconds; frames are
// joined on the exact integer stamp, which is also the (exact) Timestamp.

gtsam::Pose3 poseFromRow(const CsvReader::Row& row, size_t first) {
  const gtsam::Point3 t(row.at<double>(first), row.at<double>(first + 1),
                        row.at<double>(first + 2));
  // file order is qx qy qz qw; gtsam::Rot3 takes (w, x, y, z)
  const gtsam::Rot3 R(row.at<double>(first + 6), row.at<double>(first + 3),
                      row.at<double>(first + 4), row.at<double>(first + 5));
  return gtsam::Pose3(R, t);
}

std::ifstream openFile(const std::string& path) {
  utils::throwExceptionIfPathInvalid(path);
  std::ifstream file(path);
  if (!file.is_open()) throw std::runtime_error("Cannot open file: " + path);
  return file;
}

std::set<ObjectId> parseObjectIds(const std::string& csv) {
  std::set<ObjectId> ids;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) ids.insert(ObjectId(std::stoi(item)));
  }
  return ids;
}

}  // namespace

class Usyd4dAllLoader {
 public:
  DYNO_POINTER_TYPEDEFS(Usyd4dAllLoader)

  explicit Usyd4dAllLoader(const std::string& path) : path_(path) {
    loadCalibration();
    loadFrames();
    loadGroundTruth();
    loadImu();
  }

  cv::Mat getRGB(size_t idx) const {
    cv::Mat rgb;
    utils::loadRGB(path_ + "/rgb/" + stem(idx) + ".png", rgb);
    CHECK(!rgb.empty());
    return rgb;
  }

  cv::Mat getDepth(size_t idx) const {
    // uint16 millimetres -> CV_64F metres
    cv::Mat depth;
    utils::loadDepth(path_ + "/depth/" + stem(idx) + ".png", depth);
    CHECK(!depth.empty());
    return depth / 1000.0;
  }

  // Empty if this frame has no exported mask (object detection then runs in
  // the pipeline). Mask pixel value = object id, 0 = background.
  cv::Mat getMask(size_t idx) const {
    const std::string mask_path = path_ + "/mask/" + stem(idx) + ".png";
    if (!fs::exists(mask_path)) return cv::Mat();
    cv::Mat mask = cv::imread(mask_path, cv::IMREAD_UNCHANGED);
    CHECK(!mask.empty()) << mask_path;
    mask.convertTo(mask, CV_32SC1);
    return mask;
  }

  const GroundTruthInputPacket& getGtPacket(size_t idx) const {
    return ground_truth_packets_.at(idx);
  }

  Timestamp getTimestamp(size_t idx) const {
    return Timestamp::fromNanoseconds(stamps_.at(idx));
  }
  size_t size() const { return stamps_.size(); }

  const CameraParams& cameraParams() const { return camera_params_; }
  const ImuCalibration& imuCalibration() const { return imu_calibration_; }

  //! All IMU measurements; sent once through the single-input callback
  std::vector<ImuMeasurement> imu_measurements_;
  bool imu_measurements_sent_{false};

 private:
  std::string stem(size_t idx) const { return std::to_string(stamps_.at(idx)); }

  // Camera and IMU parameters, constructed here from the exported
  // calibration.yaml (the dataset's single calibration).
  void loadCalibration() {
    const std::string calib_path = path_ + "/calibration.yaml";
    utils::throwExceptionIfPathInvalid(calib_path);
    const YAML::Node calib = YAML::LoadFile(calib_path);

    // camera: images are undistorted, so pinhole with zero distortion
    const YAML::Node camera = calib["camera"];
    CHECK(camera["undistorted"].as<bool>())
        << "USYD-4D export must contain undistorted images";
    const auto K =
        camera["camera_matrix"].as<std::vector<std::vector<double>>>();
    const int width = camera["image_width"].as<int>();
    const int height = camera["image_height"].as<int>();
    CameraParams::IntrinsicsCoeffs intrinsics(
        {K[0][0], K[1][1], K[0][2], K[1][2]});
    CameraParams::DistortionCoeffs distortion({0, 0, 0, 0});
    camera_params_ =
        CameraParams(intrinsics, distortion, cv::Size(width, height),
                     DistortionModel::RADTAN);
    // RGB-D is used as virtual stereo; 0.1 m = the online default (baseline
    // parameter in dynosam_ros_common CameraSystem)
    camera_params_.setDepthParams(0.1);

    // IMU extrinsics: T_A_I maps IMU points into the camera optical frame
    // (p_A = T_A_I p_I), i.e. ImuCalibration::T_CI (GTSAM body_P_sensor with
    // the camera as body).
    const auto T = calib["T_A_I"].as<std::vector<std::vector<double>>>();
    gtsam::Matrix4 T_A_I;
    for (int r = 0; r < 4; r++)
      for (int c = 0; c < 4; c++) T_A_I(r, c) = T[r][c];
    imu_calibration_.T_CI = gtsam::Pose3(T_A_I);
    imu_calibration_.reference_frame = "imu_frame";

    // IMU noise: Allan-variance values from the dataset calibration
    const YAML::Node imu = calib["imu"];
    imu_calibration_.gyro_noise_density =
        imu["gyroscope_noise_density"].as<double>();
    imu_calibration_.gyro_random_walk =
        imu["gyroscope_random_walk"].as<double>();
    imu_calibration_.acc_noise_density =
        imu["accelerometer_noise_density"].as<double>();
    imu_calibration_.acc_random_walk =
        imu["accelerometer_random_walk"].as<double>();
    // Inflate the Allan-variance values. calibration.yaml keeps the raw
    // values from a static recording (av_long.bag); a moving sensor in an
    // estimator needs larger ones (unmodelled vibration, temperature, scale
    // and misalignment errors). Increasing them by 10x or more is common
    // practice, see https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model.
    // Factors chosen by a sweep (2026-12, dynosam2, full graph off, trimmed
    // mtp_1p_long_tracking_1 and mpt_2p_1): white noise x{10,20,40,80} x
    // random walk x{300,1000,3000}. The random walk dominates (x300: camera
    // APE 0.10-0.21 m, x>=1000: 0.06-0.11 m); 20 / 3000 was the most
    // consistent (0.08 m, 1.5-1.9 deg on both). Raw values gave 0.6 m.
    static constexpr double kImuNoiseDensityScale = 20.0;
    static constexpr double kImuRandomWalkScale = 3000.0;
    imu_calibration_.gyro_noise_density *= kImuNoiseDensityScale;
    imu_calibration_.acc_noise_density *= kImuNoiseDensityScale;
    imu_calibration_.gyro_random_walk *= kImuRandomWalkScale;
    imu_calibration_.acc_random_walk *= kImuRandomWalkScale;
    // not part of the sensor calibration: same fixed values as other datasets
    imu_calibration_.imu_integration_sigma = 1e-3;
    // n_gravity is set from Vicon in loadGroundTruth (W is not level)
  }

  // Frames = rgb images (sorted by stamp), each with a depth image of the
  // same stamp.
  void loadFrames() {
    const std::string rgb_dir = path_ + "/rgb";
    utils::throwExceptionIfPathInvalid(rgb_dir);
    for (const auto& file : utils::getAllFilesInDir(rgb_dir)) {
      all_stamps_.push_back(std::stoll(file.stem().string()));
    }
    std::sort(all_stamps_.begin(), all_stamps_.end());
    CHECK(!all_stamps_.empty()) << "No images in " << rgb_dir;
  }

  // Ground truth packets, aligned so the first camera pose is the identity.
  void loadGroundTruth() {
    // camera poses X_V_k (raw Vicon world), keyed by image stamp
    std::map<StampNs, gtsam::Pose3> X_V;
    {
      std::ifstream file = openFile(path_ + "/camera_pose.csv");
      CsvReader csv(file);
      auto it = csv.begin();
      for (++it; it != csv.end(); ++it) {  // skip header
        X_V[std::stoll((*it)[0])] = poseFromRow(*it, 1);
      }
    }

    // object poses L_V_k per stamp, restricted to the requested object ids
    const std::set<ObjectId> wanted = parseObjectIds(FLAGS_usyd4d_object_ids);
    std::map<StampNs, std::vector<std::pair<ObjectId, gtsam::Pose3>>> L_V;
    {
      std::ifstream file = openFile(path_ + "/object_pose.csv");
      CsvReader csv(file);
      auto it = csv.begin();
      for (++it; it != csv.end(); ++it) {
        const ObjectId object_id((*it).at<int>(1));
        if (!wanted.empty() && !wanted.count(object_id)) continue;
        L_V[std::stoll((*it)[0])].emplace_back(object_id, poseFromRow(*it, 2));
      }
    }

    // The sequence starts at the first frame with camera GT; later frames
    // without camera GT (Vicon gap/glitch) are skipped.
    size_t skipped = 0;
    for (StampNs stamp : all_stamps_) {
      if (X_V.count(stamp)) {
        stamps_.push_back(stamp);
      } else if (!stamps_.empty()) {
        skipped++;
      }
    }
    CHECK(!stamps_.empty()) << "No frame with camera ground truth in " << path_;

    // W = camera frame at the first processed frame (--starting_frame), where
    // the estimator starts at the identity
    const size_t align_idx = FLAGS_starting_frame > 0
                                 ? static_cast<size_t>(FLAGS_starting_frame)
                                 : 0u;
    CHECK_LT(align_idx, stamps_.size());
    const gtsam::Pose3 X_V_0 = X_V.at(stamps_.at(align_idx));

    // Gravity in W from Vicon (z_V up): g_W = R_V_W^T * (0, 0, -g). W is the
    // first camera frame, which is generally tilted, so (0, g, 0) would be
    // wrong. NOTE: this gives the estimator the GT gravity direction.
    static constexpr double kGravity = 9.8;
    imu_calibration_.n_gravity =
        X_V_0.rotation().unrotate(gtsam::Point3(0, 0, -kGravity));

    for (FrameId frame_id(0); frame_id < stamps_.size(); ++frame_id) {
      // frame ids are indices into the stamps
      const StampNs stamp = stamps_.at(static_cast<size_t>(frame_id));
      // camera: X_W_k = X_V_0^-1 * X_V_k
      const gtsam::Pose3& X_V_k = X_V.at(stamp);
      GroundTruthInputPacket gt_packet;
      gt_packet.frame_id_ = frame_id;
      gt_packet.timestamp_ = Timestamp::fromNanoseconds(stamp);
      gt_packet.X_world_ = X_V_0.inverse() * X_V_k;

      // objects: L_W_k = X_W_k * (X_V_k^-1 * L_V_k)
      const auto obj_it = L_V.find(stamp);
      if (obj_it != L_V.end()) {
        for (const auto& [object_id, L_V_k] : obj_it->second) {
          ObjectPoseGT object_gt;
          object_gt.frame_id_ = frame_id;
          object_gt.object_id_ = object_id;
          object_gt.L_camera_ = X_V_k.inverse() * L_V_k;
          object_gt.L_world_ = gt_packet.X_world_ * object_gt.L_camera_;
          gt_packet.object_poses_.push_back(object_gt);
        }
      }

      // motions H_W_km1_k from the previous frame's object poses
      if (frame_id > 0) {
        gt_packet.calculateAndSetMotions(ground_truth_packets_.back());
      }

      ground_truth_packets_.push_back(gt_packet);
    }

    LOG(INFO) << "USYD-4D: ground truth aligned to frame " << align_idx
              << ", gravity in W " << imu_calibration_.n_gravity.transpose();
    LOG(INFO) << "USYD-4D: " << stamps_.size() << " frames ("
              << all_stamps_.size() - stamps_.size() - skipped
              << " before the first camera GT, " << skipped
              << " skipped without camera GT)";
  }

  // imu.csv: stamp (ns), gyro_x..z (rad/s), accel_x..z (m/s^2), IMU frame
  void loadImu() {
    std::ifstream file = openFile(path_ + "/imu.csv");
    CsvReader csv(file);
    auto it = csv.begin();
    for (++it; it != csv.end(); ++it) {
      const CsvReader::Row& row = *it;
      ImuAccGyr acc_gyr;  // order: acc, gyro
      acc_gyr << row.at<double>(4), row.at<double>(5), row.at<double>(6),
          row.at<double>(1), row.at<double>(2), row.at<double>(3);
      imu_measurements_.emplace_back(
          Timestamp::fromNanoseconds(std::stoll(row[0])), acc_gyr);
    }
    LOG(INFO) << "USYD-4D: loaded " << imu_measurements_.size()
              << " IMU measurements";
  }

  std::string path_;
  std::vector<StampNs> all_stamps_;  //! every rgb image
  std::vector<StampNs> stamps_;      //! dataset frames (index = FrameId)
  std::vector<GroundTruthInputPacket> ground_truth_packets_;
  CameraParams camera_params_;
  ImuCalibration imu_calibration_;
};

struct Usyd4dTimestampLoader : public TimestampBaseLoader {
  Usyd4dAllLoader::Ptr loader_;

  Usyd4dTimestampLoader(Usyd4dAllLoader::Ptr loader)
      : loader_(CHECK_NOTNULL(loader)) {}
  std::string getFolderName() const override { return ""; }
  size_t size() const override { return loader_->size(); }
  Timestamp getItem(size_t idx) override { return loader_->getTimestamp(idx); }
};

Usyd4dLoader::Usyd4dLoader(const fs::path& dataset_path)
    : Usyd4dProvider(dataset_path) {
  LOG(INFO) << "Starting USYD-4D Loader with path " << dataset_path;

  // captured by the functional loaders below
  auto loader = std::make_shared<Usyd4dAllLoader>(dataset_path);
  auto timestamp_loader = std::make_shared<Usyd4dTimestampLoader>(loader);

  // sensor rig: RGB-D camera + IMU, parameters from the dataset calibration
  const ImuCalibration imu_calibration = loader->imuCalibration();
  ReferenceFrames reference_frames;
  reference_frames.imu_frame = imu_calibration.reference_frame;
  sensor_rig_ = std::make_shared<BasicDynoSensorRig>(
      loader->cameraParams(), DepthRigType::RGBD, imu_calibration,
      reference_frames);
  sensor_rig_->imu_enabled = FLAGS_usyd4d_use_imu;
  if (!FLAGS_usyd4d_use_imu) LOG(INFO) << "USYD-4D: IMU disabled";

  auto rgb_loader = std::make_shared<FunctionalDataFolder<cv::Mat>>(
      [loader](size_t idx) { return loader->getRGB(idx); });
  auto optical_flow_loader = std::make_shared<FunctionalDataFolder<cv::Mat>>(
      [](size_t) { return cv::Mat(); });
  auto depth_loader = std::make_shared<FunctionalDataFolder<cv::Mat>>(
      [loader](size_t idx) { return loader->getDepth(idx); });
  auto mask_loader = std::make_shared<FunctionalDataFolder<cv::Mat>>(
      [loader](size_t idx) { return loader->getMask(idx); });
  auto gt_loader =
      std::make_shared<FunctionalDataFolder<GroundTruthInputPacket>>(
          [loader](size_t idx) { return loader->getGtPacket(idx); });

  this->setLoaders(timestamp_loader, rgb_loader, optical_flow_loader,
                   depth_loader, mask_loader, gt_loader);

  auto callback = [this, loader](size_t frame_id, Timestamp timestamp,
                                 cv::Mat rgb, cv::Mat, cv::Mat depth,
                                 cv::Mat mask,
                                 GroundTruthInputPacket gt_packet) -> bool {
    CHECK_EQ(timestamp, gt_packet.timestamp_);

    if (ground_truth_packet_callback_) ground_truth_packet_callback_(gt_packet);

    // all IMU data goes to the pipeline's IMU buffer before the first frame
    if (FLAGS_usyd4d_use_imu && !loader->imu_measurements_sent_) {
      if (imu_single_input_callback_) {
        for (const auto& imu : loader->imu_measurements_) {
          imu_single_input_callback_(imu);
        }
      } else {
        LOG(WARNING) << "imu_single_input_callback_ not registered: skipping "
                        "USYD-4D IMU data";
      }
      loader->imu_measurements_sent_ = true;
    }

    ImageContainer image_container(FrameId(frame_id), timestamp);
    image_container.rgb(rgb).depth(depth);
    if (!mask.empty()) image_container.objectMotionMask(mask);

    CHECK(image_container_callback_);
    image_container_callback_(
        std::make_shared<ImageContainer>(image_container));
    return true;
  };

  this->setCallback(callback);
}

}  // namespace dyno
