#pragma once

#include <cstddef>
#include <memory>
#include <opencv4/opencv2/core/mat.hpp>
#include <optional>

#include "dynosam_nn/trackers/byte_tracker/KalmanFilter.hpp"
#include "dynosam_nn/trackers/byte_tracker/Rect.hpp"

namespace byte_track {
enum class STrackState {
  New = 0,
  Tracked = 1,
  Lost = 2,
  Removed = 3,
};

class STrack {
 public:
  STrack(const Rect<float>& rect, const cv::Mat& mask,
         const std::string& class_name, const float& score);
  ~STrack();

  const Rect<float>& getRect() const;

  /**
   * @brief The box this track is associated with: the association box if one
   * is set, otherwise its (Kalman) box, getRect().
   */
  const Rect<float>& getAssociationRect() const;
  /**
   * @brief Sets a box that replaces getRect() for association only; the Kalman
   * state is not changed.
   */
  void setAssociationRect(const Rect<float>& rect);
  void clearAssociationRect();
  cv::Mat getMask() const;
  const std::string& getClassName() const;
  const STrackState& getSTrackState() const;

  const bool& isActivated() const;
  const float& getScore() const;
  const size_t& getTrackId() const;
  const size_t& getFrameId() const;
  const size_t& getStartFrameId() const;
  const size_t& getTrackletLength() const;

  void activate(const size_t& frame_id, const size_t& track_id);
  void reActivate(const STrack& new_track, const size_t& frame_id,
                  const int& new_track_id = -1);

  void predict();
  void update(const STrack& new_track, const size_t& frame_id);

  void markAsLost();
  void markAsRemoved();

 private:
  KalmanFilter kalman_filter_;
  KalmanFilter::StateMean mean_;
  KalmanFilter::StateCov covariance_;

  Rect<float> rect_;
  //! replaces rect_ for association when set (setAssociationRect)
  std::optional<Rect<float>> association_rect_;
  cv::Mat mask_;
  std::string class_name_;
  STrackState state_;

  bool is_activated_;
  float score_;
  size_t track_id_;
  size_t frame_id_;
  size_t start_frame_id_;
  size_t tracklet_len_;

  void updateRect();
};
using STrackPtr = std::shared_ptr<STrack>;

}  // namespace byte_track
