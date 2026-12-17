#pragma once

#include <unordered_map>

#include "dynosam_common/Trajectories.hpp"
#include "dynosam_common/Types.hpp"

namespace dyno {
// TODO: MotionTrackingQuality vs FeatureTrackingQuality

/// @brief Simple enum to denote the tracking quality (from OKVIS2!)
enum class TrackingQuality {
  Good,      ///< Good quality for at least 30% of the image containing tracks.
  Marginal,  ///< Marginal quality below that 30% level.
  Lost       ///< Lost, if only one or less keypoints are matched per image.
};

/// @brief Dynamic object keyframe type
enum class DoKeyframeType {
  NonKeyFrame = 0,
  RegularKeyFrame = 1,
  AnchorKeyFrame = 2
};

struct ViTrackingState {
  FrameId frame_id;
  bool is_keyframe{false};
};

struct DoTrackingState {
  FrameId frame_id;
  ObjectId object_id;
  DoKeyframeType keyframe_type{DoKeyframeType::NonKeyFrame};

  bool isKeyframe() const {
    return keyframe_type != DoKeyframeType::NonKeyFrame;
  }
};

}  // namespace dyno
