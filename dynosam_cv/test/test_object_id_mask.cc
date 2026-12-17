#include <gtest/gtest.h>

#include <opencv4/opencv2/core.hpp>

#include "dynosam_cv/ObjectIdMask.hpp"

using namespace dyno;

TEST(ObjectIdMask, DepthFollowsUnderlyingType) {
  EXPECT_EQ(cv::DataType<ObjectId>::type, CV_32SC1);
  EXPECT_EQ(cv::traits::Type<ObjectId>::value, CV_32SC1);
  EXPECT_EQ(cv::traits::Depth<ObjectId>::value, CV_32S);
}

TEST(ObjectIdMask, ReadWriteIntMaskAsObjectId) {
  cv::Mat mask(3, 4, CV_32SC1, cv::Scalar(0));
  mask.at<int>(1, 2) = 7;

  // read an int mask as ObjectIds
  EXPECT_EQ(mask.at<ObjectId>(1, 2), ObjectId(7));
  EXPECT_EQ(mask.at<ObjectId>(0, 0), background_label);
  EXPECT_EQ(mask.ptr<ObjectId>(1)[2], ObjectId(7));

  // write ObjectIds, read back as int
  mask.at<ObjectId>(2, 3) = ObjectId(4);
  EXPECT_EQ(mask.at<int>(2, 3), 4);
}

TEST(ObjectIdMask, TypedMatSharesData) {
  cv::Mat mask(2, 2, CV_32SC1, cv::Scalar(3));
  cv::Mat_<ObjectId> typed = mask;  // same type: no copy
  EXPECT_EQ(typed.data, mask.data);
  EXPECT_EQ(typed(1, 1), ObjectId(3));

  // (no fill-value constructor: OpenCV fills through cv::Scalar, which needs
  // a number; fill with setTo(static_cast<int>(j)) instead)
  cv::Mat_<ObjectId> created(2, 2);
  created(0, 1) = ObjectId(5);
  EXPECT_EQ(created.type(), CV_32SC1);
  EXPECT_EQ(cv::Mat(created).at<int>(0, 1), 5);
}
