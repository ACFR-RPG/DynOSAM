#pragma once

#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "dynosam_core/DynamicObjects.hpp"
#include "dynosam_nn/trackers/byte_tracker/STrack.hpp"
#include "dynosam_nn/trackers/byte_tracker/lapjv.hpp"

namespace byte_track {
class ByteTracker {
 public:
  /**
   * @brief What happened to one track (or new detection) in the last update,
   * for debugging the association.
   */
  struct AssociationRecord {
    enum class Outcome {
      //! matched in the first (high confidence) association
      kMatchedHigh,
      //! matched in the second (low confidence) association
      kMatchedLow,
      //! an unconfirmed track matched in the last association
      kMatchedUnconfirmed,
      //! existing track not matched
      kUnmatched,
      //! new track started from an unmatched detection
      kNew
    };
    size_t track_id{0};
    //! the track's own (Kalman-predicted) box; for a new track its detection
    Rect<float> kalman_rect;
    //! box given in predicted_rects, used instead for association
    std::optional<Rect<float>> predicted_rect;
    //! the detection it was matched with (or started from)
    std::optional<Rect<float>> detection_rect;
    Outcome outcome{Outcome::kUnmatched};
  };

  ByteTracker(const int &frame_rate = 15, const int &track_buffer = 30,
              const float &track_thresh = 0.5, const float &high_thresh = 0.6,
              const float &match_thresh = 0.8);
  ~ByteTracker();

  std::vector<STrackPtr> update(
      const std::vector<dyno::ObjectDetection> &objects);

  /**
   * @brief Update with predicted boxes that replace the Kalman-predicted box of
   * some tracks for association.
   *
   * Each track whose id is in predicted_rects is associated with that box
   * instead of its Kalman-predicted one in every association stage. The Kalman
   * filter itself is unchanged (a matched detection updates it as usual), and
   * the boxes only apply to this update.
   *
   * @param objects untracked detections of this image
   * @param predicted_rects track id -> box to associate that track with
   * @return std::vector<STrackPtr> the tracked (activated) tracks
   */
  std::vector<STrackPtr> update(
      const std::vector<dyno::ObjectDetection> &objects,
      const std::unordered_map<size_t, Rect<float>> &predicted_rects);

  /**
   * @brief What happened to every track in the last update (debugging).
   */
  const std::vector<AssociationRecord> &lastAssociation() const {
    return last_association_;
  }

 private:
  std::vector<STrackPtr> jointStracks(
      const std::vector<STrackPtr> &a_tlist,
      const std::vector<STrackPtr> &b_tlist) const;

  std::vector<STrackPtr> subStracks(
      const std::vector<STrackPtr> &a_tlist,
      const std::vector<STrackPtr> &b_tlist) const;

  void removeDuplicateStracks(const std::vector<STrackPtr> &a_stracks,
                              const std::vector<STrackPtr> &b_stracks,
                              std::vector<STrackPtr> &a_res,
                              std::vector<STrackPtr> &b_res) const;

  void linearAssignment(const std::vector<std::vector<float>> &cost_matrix,
                        const int &cost_matrix_size,
                        const int &cost_matrix_size_size, const float &thresh,
                        std::vector<std::vector<int>> &matches,
                        std::vector<int> &b_unmatched,
                        std::vector<int> &a_unmatched) const;

  std::vector<std::vector<float>> calcIouDistance(
      const std::vector<STrackPtr> &a_tracks,
      const std::vector<STrackPtr> &b_tracks) const;

  std::vector<std::vector<float>> calcIous(
      const std::vector<Rect<float>> &a_rect,
      const std::vector<Rect<float>> &b_rect) const;

  double execLapjv(const std::vector<std::vector<float>> &cost,
                   std::vector<int> &rowsol, std::vector<int> &colsol,
                   bool extend_cost = false,
                   float cost_limit = std::numeric_limits<float>::max(),
                   bool return_cost = true) const;

 private:
  const float track_thresh_;
  const float high_thresh_;
  const float match_thresh_;
  const size_t max_time_lost_;

  size_t frame_id_;
  size_t track_id_count_;

  std::vector<STrackPtr> tracked_stracks_;
  std::vector<STrackPtr> lost_stracks_;
  std::vector<STrackPtr> removed_stracks_;

  //! filled by every update (see lastAssociation)
  std::vector<AssociationRecord> last_association_;
};
}  // namespace byte_track
