/*
 *   Copyright (c) 2025 ACFR-RPG, University of Sydney, Jesse Morris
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

#include "dynosam_common/SensorModels.hpp"

#include "dynosam_common/Exceptions.hpp"

namespace dyno {

LandmarkStatus LandmarkStatus::Static(const Value& lmk, FrameId frame_id,
                                      Timestamp timestamp,
                                      TrackletId tracklet_id,
                                      ReferenceFrame reference_frame) {
  return LandmarkStatus(lmk, frame_id, timestamp, tracklet_id, background_label,
                        reference_frame);
}

LandmarkStatus LandmarkStatus::StaticInLocal(const Value& lmk, FrameId frame_id,
                                             Timestamp timestamp,
                                             TrackletId tracklet_id) {
  return LandmarkStatus(lmk, frame_id, timestamp, tracklet_id, background_label,
                        ReferenceFrame::LOCAL);
}

LandmarkStatus LandmarkStatus::StaticInGlobal(const Value& lmk,
                                              FrameId frame_id,
                                              Timestamp timestamp,
                                              TrackletId tracklet_id) {
  return LandmarkStatus(lmk, frame_id, timestamp, tracklet_id, background_label,
                        ReferenceFrame::GLOBAL);
}

LandmarkStatus LandmarkStatus::Dynamic(const Value& lmk, FrameId frame_id,
                                       Timestamp timestamp,
                                       TrackletId tracklet_id,
                                       ObjectId object_id,
                                       ReferenceFrame reference_frame) {
  CHECK(object_id != background_label);
  return LandmarkStatus(lmk, frame_id, timestamp, tracklet_id, object_id,
                        reference_frame);
}

LandmarkStatus LandmarkStatus::DynamicInLocal(const Value& lmk,
                                              FrameId frame_id,
                                              Timestamp timestamp,
                                              TrackletId tracklet_id,
                                              ObjectId object_id) {
  CHECK(object_id != background_label);
  return LandmarkStatus(lmk, frame_id, timestamp, tracklet_id, object_id,
                        ReferenceFrame::LOCAL);
}

LandmarkStatus LandmarkStatus::DynamicInGlobal(const Value& lmk,
                                               FrameId frame_id,
                                               Timestamp timestamp,
                                               TrackletId tracklet_id,
                                               ObjectId object_id) {
  CHECK(object_id != background_label);
  return LandmarkStatus(lmk, frame_id, timestamp, tracklet_id, object_id,
                        ReferenceFrame::GLOBAL);
}

}  // namespace dyno
