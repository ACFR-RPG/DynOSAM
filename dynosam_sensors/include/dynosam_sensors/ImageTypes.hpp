#pragma once

#include <atomic>
#include <exception>
#include <mutex>
#include <opencv4/opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "dynosam_common/Exceptions.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_common/utils/Tuple.hpp"
#include "dynosam_cv/CvUtils.hpp"

namespace dyno {

template <typename IMAGETYPE>
struct image_traits;

template <typename IMAGETYPE>
struct ImageWrapper;

class InvalidImageTypeException : public DynosamException {
 public:
  explicit InvalidImageTypeException(const std::string& reason)
      : DynosamException("Invalid image type exception: " + reason) {}
};

struct ImagePyramid {
  std::vector<cv::Mat> levels;
  cv::Mat mono;

  std::atomic_int hits{0};
  std::atomic_int recomputes{0};
  mutable std::mutex mtx;

  ImagePyramid() = default;
  ImagePyramid(const ImagePyramid& other);
  ImagePyramid& operator=(const ImagePyramid& other);
  ImagePyramid(ImagePyramid&& other) noexcept;
  ImagePyramid& operator=(ImagePyramid&& other) noexcept;
  ~ImagePyramid();

  void reserve(int max_level);
  void clear();
  ImagePyramid clone() const;
};

// Minimal type-erased interface. Image-specific functionality belongs
// elsewhere.
struct ImageBase {
  virtual ~ImageBase() = default;
  virtual std::unique_ptr<ImageBase> shallowCopy() const = 0;
  virtual std::unique_ptr<ImageBase> deepCopy() const = 0;
  virtual cv::Mat mat() const = 0;
  virtual std::string toString() const = 0;

  template <typename IMAGETYPE>
  const ImageWrapper<IMAGETYPE>& cast() const;

  template <typename IMAGETYPE>
  ImageWrapper<IMAGETYPE>& cast();
};

// Data types must provide image() const/non-const and clone(), be default
// constructable and be constructableb by a cv::mat
template <typename Data>
struct ImageBaseT : ImageBase {
  using This = ImageBaseT<Data>;

  Data data{};

  ImageBaseT() = default;
  ImageBaseT(const cv::Mat& mat) : data(mat) {}
  explicit ImageBaseT(const Data& d) : data(d) {}
  explicit ImageBaseT(Data&& d) : data(std::move(d)) {}

  const cv::Mat& image() const { return data.image(); }
  cv::Mat& image() { return data.image(); }

  operator const cv::Mat&() const { return image(); }
  operator cv::Mat&() { return image(); }

  bool exists() const { return !image().empty(); }

  cv::Mat mat() const override { return image(); }

  std::unique_ptr<ImageBase> shallowCopy() const override {
    return std::make_unique<This>(data);
  }

  std::unique_ptr<ImageBase> deepCopy() const override {
    return std::make_unique<This>(data.clone());
  }

  virtual std::string toString() const override {
    return (exists() ? dyno::to_string(image().size()) : "Empty");
  }
};

template <typename IMAGETYPE>
struct ImageWrapper : ImageBaseT<typename IMAGETYPE::Data> {
  using Type = IMAGETYPE;
  using Data = typename IMAGETYPE::Data;
  using This = ImageWrapper<Type>;
  using Base = ImageBaseT<Data>;

  ImageWrapper() = default;
  ImageWrapper(const cv::Mat& img);
  explicit ImageWrapper(const Data& d) : Base(d) {}
  explicit ImageWrapper(Data&& d) : Base(std::move(d)) {}

  Data* operator->() { return &this->data; }
  const Data* operator->() const { return &this->data; }

  std::unique_ptr<ImageBase> shallowCopy() const override {
    return std::make_unique<This>(this->data);
  }

  std::unique_ptr<ImageBase> deepCopy() const override {
    return std::make_unique<This>(this->data.clone());
  }

  This clone() const { return This(this->data.clone()); }

  cv::Mat toRGB() const { return Type::toRGB(*this); }

  std::string toString() const override {
    std::stringstream ss;
    ss << type_name<This>() << ": " << Base::toString();
    return ss.str();
  }
};

template <typename IMAGETYPE>
const ImageWrapper<IMAGETYPE>& ImageBase::cast() const {
  return dynamic_cast<const ImageWrapper<IMAGETYPE>&>(*this);
}

template <typename IMAGETYPE>
ImageWrapper<IMAGETYPE>& ImageBase::cast() {
  return dynamic_cast<ImageWrapper<IMAGETYPE>&>(*this);
}

// Simple shared storage for image types without extra per-type state.
struct ImageData {
  cv::Mat img;

  const cv::Mat& image() const { return img; }
  cv::Mat& image() { return img; }

  ImageData() = default;
  ImageData(const cv::Mat& image) : img(image) {}
  explicit ImageData(cv::Mat&& image) : img(std::move(image)) {}

  ImageData clone() const {
    ImageData out;
    out.img = img.clone();
    return out;
  }
};

// RGB/mono-specific storage and cached pyramid.
struct RGBMonoImageData : public ImageData {
  mutable ImagePyramid pyramid;

  RGBMonoImageData() = default;
  RGBMonoImageData(const cv::Mat& image) : ImageData(image) {}
  explicit RGBMonoImageData(cv::Mat&& image) : ImageData(std::move(image)) {}

  RGBMonoImageData clone() const {
    RGBMonoImageData out;
    out.img = img.clone();
    out.pyramid = pyramid.clone();
    return out;
  }

  const ImagePyramid& computeImagePyramid(const cv::Size& win_size,
                                          int max_level,
                                          bool force_recompute = false) const;
};

struct ImageType {
  struct RGBMono {
    using Data = RGBMonoImageData;
    static void validate(const cv::Mat& input);
    static std::string name() { return "RGBMono"; }
    static cv::Mat toRGB(const ImageWrapper<RGBMono>& image);
    static cv::Mat toMono(const ImageWrapper<RGBMono>& image);
  };

  struct Depth {
    using Data = ImageData;
    constexpr static int OpenCVType = CV_64F;
    static void validate(const cv::Mat& input);
    static std::string name() { return "Depth"; }
    static cv::Mat toRGB(const ImageWrapper<Depth>& image);
  };

  struct OpticalFlow {
    using Data = ImageData;
    constexpr static int OpenCVType = CV_32FC2;
    static void validate(const cv::Mat& input);
    static std::string name() { return "OpticalFlow"; }
    static cv::Mat toRGB(const ImageWrapper<OpticalFlow>& image);
  };

  struct SemanticMask {
    using Data = ImageData;
    constexpr static int OpenCVType = CV_32SC1;
    static void validate(const cv::Mat& input);
    static std::string name() { return "SemanticMask"; }
    static cv::Mat toRGB(const ImageWrapper<SemanticMask>& image);
  };

  struct MotionMask {
    using Data = ImageData;
    constexpr static int OpenCVType = CV_32SC1;
    static void validate(const cv::Mat& input);
    static std::string name() { return "MotionMask"; }
    static cv::Mat toRGB(const ImageWrapper<MotionMask>& image);
  };

  struct ClassSegmentation {
    using Data = ImageData;
    constexpr static int OpenCVType = CV_32SC1;
    static void validate(const cv::Mat& input);
    static std::string name() { return "ClassSegmentation"; }
    static cv::Mat toRGB(const ImageWrapper<ClassSegmentation>& image);

    enum Labels { Undefined = 0, Road, Rider };
  };

  static_assert(SemanticMask::OpenCVType == MotionMask::OpenCVType);
  static_assert(ClassSegmentation::OpenCVType == MotionMask::OpenCVType);
};

template <typename IMAGETYPE>
struct image_traits_impl {
  using type = IMAGETYPE;
  constexpr static int OpenCVType = IMAGETYPE::OpenCVType;
  static void validate(const cv::Mat& input) { IMAGETYPE::validate(input); }
  static std::string name() { return IMAGETYPE::name(); }

  static cv::Mat convertTo(const cv::Mat& input, bool clone = false) {
    cv::Mat converted = clone ? input.clone() : input;
    converted.convertTo(converted, OpenCVType);
    return converted;
  }
};

template <>
struct image_traits<ImageType::RGBMono>
    : image_traits_impl<ImageType::RGBMono> {};
template <>
struct image_traits<ImageType::Depth> : image_traits_impl<ImageType::Depth> {};
template <>
struct image_traits<ImageType::OpticalFlow>
    : image_traits_impl<ImageType::OpticalFlow> {};
template <>
struct image_traits<ImageType::SemanticMask>
    : image_traits_impl<ImageType::SemanticMask> {};
template <>
struct image_traits<ImageType::MotionMask>
    : image_traits_impl<ImageType::MotionMask> {};
template <>
struct image_traits<ImageType::ClassSegmentation>
    : image_traits_impl<ImageType::ClassSegmentation> {};

using WrappedRGBMono = ImageWrapper<ImageType::RGBMono>;
using WrappedDepth = ImageWrapper<ImageType::Depth>;
using WrappedOpticalFlow = ImageWrapper<ImageType::OpticalFlow>;
using WrappedSemanticMask = ImageWrapper<ImageType::SemanticMask>;
using WrappedMotionMask = ImageWrapper<ImageType::MotionMask>;
using WrappedClassSegmentation = ImageWrapper<ImageType::ClassSegmentation>;

}  // namespace dyno

#include "dynosam_sensors/ImageTypes-inl.hpp"
