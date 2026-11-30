
#include <glog/logging.h>
#include <gtest/gtest.h>

#include "dynosam_sensors/ImageContainer.hpp"
#include "dynosam_sensors/ImageTypes.hpp"

using namespace dyno;

TEST(ImageType, testRGBMonoValidation) {
  {
    // invalid type
    cv::Mat input(cv::Size(50, 50), CV_64F);
    EXPECT_THROW({ ImageType::RGBMono::validate(input); },
                 InvalidImageTypeException);
  }

  {
    // okay type
    cv::Mat input(cv::Size(50, 50), CV_8UC1);
    EXPECT_NO_THROW({ ImageType::RGBMono::validate(input); });
  }

  {
    // okay type
    cv::Mat input(cv::Size(50, 50), CV_8UC3);
    EXPECT_NO_THROW({ ImageType::RGBMono::validate(input); });
  }
}

TEST(ImageType, testDepthValidation) {
  {
    // okay type
    cv::Mat input(cv::Size(50, 50), CV_64F);
    EXPECT_NO_THROW({ ImageType::Depth::validate(input); });
  }

  {
    // invalud type
    cv::Mat input(cv::Size(50, 50), CV_8UC3);
    EXPECT_THROW({ ImageType::Depth::validate(input); },
                 InvalidImageTypeException);
  }
}

TEST(ImageType, testOpticalFlowValidation) {
  {
    // okay type
    cv::Mat input(cv::Size(50, 50), CV_32FC2);
    EXPECT_NO_THROW({ ImageType::OpticalFlow::validate(input); });
  }

  {
    // invalud type
    cv::Mat input(cv::Size(50, 50), CV_8UC3);
    EXPECT_THROW({ ImageType::OpticalFlow::validate(input); },
                 InvalidImageTypeException);
  }
}

TEST(ImageType, testSemanticMaskValidation) {
  // TODO:
}

TEST(ImageType, testMotionMaskValidation) {
  // TODO:
}

TEST(ImageContainerV2, testBasicAdd) {
  ImageContainer container;
  EXPECT_EQ(container.size(), 0u);
  EXPECT_TRUE(container.exists("rgb") == false);

  cv::Mat input(cv::Size(50, 50), CV_8UC3);
  container.add<ImageType::RGBMono>("rgb", input);
  EXPECT_TRUE(container.exists("rgb"));

  EXPECT_EQ(container.size(), 1u);
  ImageWrapper<ImageType::RGBMono> wrapped =
      container.at<ImageType::RGBMono>("rgb");
  EXPECT_TRUE(wrapped.exists());

  cv::Mat retrieved_image = wrapped;
  EXPECT_EQ(retrieved_image.data, input.data);
}

TEST(ImageContainerV2, testBasicAddWrongType) {
  ImageContainer container;
  EXPECT_EQ(container.size(), 0u);

  cv::Mat input(cv::Size(50, 50), CV_8UC3);
  container.add<ImageType::RGBMono>("rgb", input);
  EXPECT_THROW({ container.at<ImageType::OpticalFlow>("rgb"); },
               MismatchedImageWrapperTypes);
}

TEST(ImageContainerV2, testInvalidImageInput) {
  ImageContainer container;
  EXPECT_EQ(container.size(), 0u);

  cv::Mat optical_flow(cv::Size(25, 25), CV_32FC2);
  // request RGBMono but give optical flow type!!
  EXPECT_THROW({ container.add<ImageType::RGBMono>("rgb", optical_flow); },
               InvalidImageTypeException);
}

TEST(ImageContainerV2, testMultiAdd) {
  ImageContainer container;
  EXPECT_EQ(container.size(), 0u);

  cv::Mat input(cv::Size(50, 50), CV_8UC3);
  cv::Mat optical_flow(cv::Size(25, 25), CV_32FC2);
  container.add<ImageType::RGBMono>("rgb", input);
  container.add<ImageType::OpticalFlow>("flow", optical_flow);
  EXPECT_TRUE(container.exists("rgb"));
  EXPECT_TRUE(container.exists("flow"));

  EXPECT_EQ(container.size(), 2u);
  {
    ImageWrapper<ImageType::RGBMono> wrapped =
        container.at<ImageType::RGBMono>("rgb");
    EXPECT_TRUE(wrapped.exists());
  }

  EXPECT_EQ(container.size(), 2u);
  {
    ImageWrapper<ImageType::OpticalFlow> wrapped =
        container.at<ImageType::OpticalFlow>("flow");
    EXPECT_TRUE(wrapped.exists());
  }
}

TEST(ImageContainerV2, CopySharesCvMatData) {
  ImageContainer container1;
  cv::Mat img = cv::Mat::ones(10, 10, CV_8UC1);
  container1.rgb(img);

  // Copy container
  ImageContainer container2 = container1;

  // Check they share the same underlying data pointer
  auto& mat1 = container1.rgb();
  auto& mat2 = container2.rgb();

  // cv::Mat::data returns the underlying pixel data pointer
  EXPECT_EQ(mat1.image().data, mat2.image().data);
  EXPECT_EQ(container1.frameId(), container2.frameId());
  EXPECT_EQ(container1.timestamp(), container2.timestamp());

  // Modifying one should affect the other (since shared)
  mat1.image().at<uint8_t>(0, 0) = 42;
  EXPECT_EQ(mat2.image().at<uint8_t>(0, 0), 42);
}

TEST(ImageContainerV2, ExplicitDeepCopyCreatesNewData) {
  ImageContainer container1;
  cv::Mat img = cv::Mat::ones(10, 10, CV_8UC1);
  container1.rgb(img);

  // Make a deep copy of the cv::Mat inside container2
  ImageContainer container2 = container1.clone();

  EXPECT_EQ(container1.frameId(), container2.frameId());
  EXPECT_EQ(container1.timestamp(), container2.timestamp());

  auto& mat1 = container1.rgb();
  auto& mat2 = container2.rgb();

  EXPECT_NE(mat1.image().data, mat2.image().data);

  // Changing one does NOT affect the other
  mat1.image().at<uint8_t>(0, 0) = 42;
  EXPECT_NE(mat2.image().at<uint8_t>(0, 0), 42);
}

TEST(ImageContainerV2, MoveConstructorTransfersOwnership) {
  ImageContainer original;
  cv::Mat img = cv::Mat::ones(5, 5, CV_8UC1);
  original.rgb(img);
  EXPECT_TRUE(original.hasRgb());
  EXPECT_EQ(original.size(), 1);

  ImageContainer moved_to = std::move(original);

  EXPECT_FALSE(original.hasRgb());
  // Original is in valid, empty state
  EXPECT_EQ(original.size(), 0);

  cv::Mat& mat1 = moved_to.rgb();

  EXPECT_THROW({ original.rgb(); }, ImageKeyDoesNotExist);

  // Changing the moved image works as expected
  mat1.at<uint8_t>(0, 0) = 99;
  EXPECT_EQ(mat1.at<uint8_t>(0, 0), 99);

  // The original container should now be empty
  EXPECT_EQ(original.size(), 0);
}
