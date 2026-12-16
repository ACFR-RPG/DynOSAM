#pragma once

#include <opencv4/opencv2/core/traits.hpp>
#include <type_traits>

#include "dynosam_common/Types.hpp"

// Object masks are cv::Mats whose pixels are object ids (CV_32SC1, background
// = background_label). This lets OpenCV treat dyno::ObjectId as a pixel type,
// so a mask is read and written as ObjectIds directly:
//
//   const ObjectId j = mask.at<ObjectId>(r, c);
//   cv::Mat_<ObjectId> typed_mask = mask;
//
// Only ObjectId is a pixel type: other strong ids (FrameId, TrackletId) have no
// meaning as pixels, so mask.at<FrameId> does not compile. The depth follows
// ObjectId's underlying type. As for any OpenCV element type, the Mat's runtime
// type is not checked at compile time (mask.at<ObjectId> on a CV_32F mat is as
// wrong as mask.at<int> on it).

// Why ObjectId must have exactly the layout of its underlying type (int):
//
// OpenCV never converts pixels. A cv::Mat is raw bytes plus a row stride
// (step), and element access reinterprets the bytes at a computed address:
//
//   mask.at<T>(r, c)  ~  reinterpret_cast<T*>(mask.data + r * mask.step)[c]
//
// i.e. the byte offset is r * step + c * sizeof(T). A CV_32SC1 mask holds one
// int every 4 bytes, so mask.at<ObjectId>(r, c) is only correct if 4 bytes at
// that address *are* an ObjectId:
//  - same size: sizeof(T) is the step between pixels. An 8 byte ObjectId
//    would read pixel 2c (two pixels' bytes as one value) and run past the
//    end of each row: wrong data / out-of-bounds reads, no compile error.
//  - same bytes: the int must be the object's only content, at offset 0.
//  - trivially copyable: OpenCV copies/clones/resizes Mats with byte copies
//    (memcpy), never calling constructors, copy operators or destructors.
//
// NamedId<Tag, int> holds exactly one int and nothing else, so this holds
// today. It would silently break (every mask read corrupted, still compiling)
// if NamedId gained, e.g.:
//  - a virtual function (adds a vtable pointer: 16 bytes, value at offset 8),
//  - a second member, e.g. an "is initialised" flag (size grows + padding),
//  - alignas(8), or a base class with data members,
//  - a user-defined copy constructor/assignment/destructor (no longer
//    trivially copyable, so OpenCV's byte copies would bypass it).
// This assert turns any such change into a compile error here.
//
// Note: strictly by the C++ standard, accessing int memory through an
// ObjectId* is an aliasing grey area even with identical layout. All
// compilers handle it as intended; it is what OpenCV does with its own
// cv::Vec / cv::Point element types, and C++20 implicit-lifetime rules for
// trivially copyable types largely cover it. The fully conservative
// alternative is to read pixels as int and construct ObjectId(...) at each use.
static_assert(sizeof(dyno::ObjectId) == sizeof(dyno::ObjectId::value_type) &&
                  std::is_trivially_copyable_v<dyno::ObjectId>,
              "ObjectId must have the layout of its underlying type to be "
              "used as a mask pixel");

namespace cv {

template <>
class DataType<dyno::ObjectId> : public DataType<dyno::ObjectId::value_type> {
 public:
  typedef dyno::ObjectId value_type;
  typedef value_type work_type;
  typedef value_type channel_type;
  typedef value_type vec_type;
};

namespace traits {
template <>
struct Depth<dyno::ObjectId> : Depth<dyno::ObjectId::value_type> {};
template <>
struct Type<dyno::ObjectId> : Type<dyno::ObjectId::value_type> {};
}  // namespace traits

}  // namespace cv
