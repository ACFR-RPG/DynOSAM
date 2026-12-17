#include <glog/logging.h>
#include <gtest/gtest.h>

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/xfeatures2d.hpp>
#include <stdexcept>

#include "dynosam2/frontend/Frame.hpp"
#include "dynosam_sensors/ImageContainer.hpp"

using namespace dyno2;

namespace {

constexpr int kRows = 240;
constexpr int kCols = 320;

/// Textured image (smoothed noise, fixed seed) with an all-background mask:
/// Frame::setImages needs both the RGB image and the object mask
dyno::ImageContainer makeImages() {
  cv::Mat rgb(kRows, kCols, CV_8UC3);
  cv::RNG rng(42);
  rng.fill(rgb, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(rgb, rgb, cv::Size(3, 3), 0);
  cv::Mat mask(kRows, kCols, dyno::ImageType::MotionMask::OpenCVType,
               cv::Scalar(static_cast<int>(dyno::background_label)));

  dyno::ImageContainer images(FrameId(0), dyno::Timestamp());
  images.rgb(rgb);
  images.objectMotionMask(mask);
  return images;
}

/// Frame with the given keypoints (left pixel; ids 0..n-1)
ViFrame::Ptr makeFrame(const std::vector<cv::Point2f>& keypoints) {
  auto frame = std::make_shared<ViFrame>(FrameId(0), Timestamp::fromSeconds(0));
  for (size_t i = 0; i < keypoints.size(); i++) {
    const auto& kp = keypoints[i];
    frame->ids.push_back(TrackletId(i));
    frame->measurements.emplace_back(kp.x, kp.x - 10.0, kp.y);
    frame->lmks_C.emplace_back(0, 0, 1);
    frame->age.push_back(1);
    frame->local_indices[TrackletId(i)] = i;
  }
  return frame;
}

/// Interior keypoints, plus two at the border (indices 1 and 3) that the
/// extractors drop
std::vector<cv::Point2f> testKeypoints() {
  return {{160, 120}, {2, 2}, {100, 80}, {kCols - 3, 100}, {220, 170}};
}

void checkDescribe(cv::Ptr<cv::Feature2D> describer) {
  const dyno::ImageContainer images = makeImages();
  const std::vector<cv::Point2f> keypoints = testKeypoints();
  ViFrame::Ptr frame = makeFrame(keypoints);
  frame->setImages(images);

  ASSERT_TRUE(frame->describe(describer));
  ASSERT_TRUE(frame->hasDescriptors());
  EXPECT_EQ(frame->descriptorSize(), describer->descriptorSize());

  const cv::Mat mono = dyno::ImageType::RGBMono::toMono(images.rgb());
  for (size_t i = 0; i < keypoints.size(); i++) {
    const auto [valid, descriptor] = frame->getDescriptorByIndex(i);

    // the same keypoint described on its own
    std::vector<cv::KeyPoint> single{cv::KeyPoint(keypoints[i], 3)};
    cv::Mat expected;
    describer->compute(mono, single, expected);

    if (expected.rows == 0) {
      // dropped by the extractor (border): invalid
      EXPECT_FALSE(valid) << "keypoint " << i;
      continue;
    }
    ASSERT_TRUE(valid) << "keypoint " << i;
    ASSERT_NE(descriptor, nullptr);
    const cv::Mat row(1, frame->descriptorSize(), CV_8U,
                      const_cast<uint8_t*>(descriptor));
    EXPECT_EQ(cv::norm(row, expected.row(0), cv::NORM_HAMMING), 0)
        << "keypoint " << i;
  }

  // the border keypoints are dropped by both extractors
  EXPECT_FALSE(frame->getDescriptorByIndex(1).first);
  EXPECT_FALSE(frame->getDescriptorByIndex(3).first);
  // and the interior ones are kept
  EXPECT_TRUE(frame->getDescriptorByIndex(0).first);
  EXPECT_TRUE(frame->getDescriptorByIndex(2).first);
  EXPECT_TRUE(frame->getDescriptorByIndex(4).first);
}

}  // namespace

TEST(ViFrameDescribe, BriskDescriptorsFollowKeypointIndex) {
  checkDescribe(cv::BRISK::create());
}

TEST(ViFrameDescribe, BriefDescriptorsFollowKeypointIndex) {
  checkDescribe(cv::xfeatures2d::BriefDescriptorExtractor::create());
}

TEST(ViFrameDescribe, NoImagesNoDescriptors) {
  ViFrame::Ptr frame = makeFrame(testKeypoints());
  EXPECT_FALSE(frame->describe(cv::BRISK::create()));
  EXPECT_FALSE(frame->hasDescriptors());
}

TEST(ViFrameDescribe, OutOfRangeIndexThrows) {
  const dyno::ImageContainer images = makeImages();
  ViFrame::Ptr frame = makeFrame(testKeypoints());
  frame->setImages(images);
  ASSERT_TRUE(frame->describe(cv::BRISK::create()));
  EXPECT_THROW(frame->getDescriptorByIndex(testKeypoints().size()),
               std::out_of_range);
}
