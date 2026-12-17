#pragma once

#include <optional>

#include "dynosam2/estimator/SlamBackend.hpp"
#include "dynosam2/frontend/Frame.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_common/viz/Colour.hpp"
#include "dynosam_core/DynamicObjects.hpp"
#include "dynosam_sensors/ImageContainer.hpp"

namespace dyno2 {

/**
 * @brief Responsible for visualizing matching and tracking results
 *
 */
class FrontendViz {
 public:
  struct Data {
    // TODO: plus tracking state!
    template <typename FRAME>
    struct FrameTracks {
      std::shared_ptr<FRAME> frame;
      std::vector<TrackletId> correspondences;
      std::vector<KeypointIdentifier> measurements;
      bool is_keyframe = false;
      TrackingQuality tracking_quality = TrackingQuality::Good;
      //! VIO map matching at this frame (background only); unset when it
      //! did not run
      std::optional<VioMapMatchingResult> map_matching;
    };
    typedef FrameTracks<ViFrame> ViFrameTracks;
    typedef FrameTracks<DoFrame> DoFrameTracks;

    dyno::ImageContainer::Ptr images;
    dyno::ObjectDetectionResult object_detection;

    ViFrameTracks vi_tracks;
    std::unordered_map<dyno::ObjectId, DoFrameTracks> do_tracks;

    /// @}
    /// @name Other miscelaneous
    /// @{
    Timestamp dt;

    typedef std::shared_ptr<Data> Ptr;
  };

  FrontendViz(const SlamBackend& estimator);

  cv::Mat draw(Data::Ptr data);

 private:
  const SlamBackend& estimator_;
  std::unordered_map<ObjectId, size_t> keyframe_count_;

  void updateKeyframeCount(ObjectId oid, bool is_keyframe);
  void writeFrameInfo(cv::Mat& canvas, const std::string& info_string) const;

  /// @brief Internal object state used for drawing target-lock
  struct TemporalObjectState {
    dyno::ObjectId object_id;

    //! negative = not seen yet
    dyno::Timestamp first_seen_time{std::chrono::seconds(-1)};
    dyno::Timestamp last_seen_time{std::chrono::seconds(-1)};

    float appear_progress = 0.0f;

    mutable std::array<cv::Point2f, 4> filtered_corners;
    mutable bool corners_initialized = false;
  };

  void updateObjectTrackingBox(cv::Mat& canvas,
                               const dyno::TrackedObjectDetection& detection,
                               dyno::Timestamp now);

  //! How long (in seconds) for 'lock on'
  static constexpr float appear_duration_sec_ = 0.6f;
  //! higher = snappier
  static constexpr float corner_smoothing_alpha_ = 0.6f;
  std::unordered_map<ObjectId, TemporalObjectState> states_;

  inline static const cv::Scalar red{Color::red().bgra()};
  inline static const cv::Scalar green{Color::green().bgra()};
  inline static const cv::Scalar blue{Color::blue().bgra()};
  inline static const cv::Scalar yellow{Color::yellow().bgra()};

  /// Rings around the landmarks re-found by VIO map matching (thicker when
  /// the link is to a keyframe outside the VIO window); returns the info
  /// text
  std::string drawMapMatches(cv::Mat& img_rgb, const ViFrame& frame,
                             const VioMapMatchingResult& map_matching) const;
};

}  // namespace dyno2
