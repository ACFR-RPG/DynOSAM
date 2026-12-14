#pragma once

#include <algorithm>
#include <vector>

#include "dynosam2/estimator/DoGraph.hpp"
#include "dynosam2/estimator/FullGraph.hpp"
#include "dynosam2/estimator/VioGraph.hpp"
#include "dynosam_common/Types.hpp"

namespace dyno2 {

/**
 * @brief Changes the contents of one real-time BA graph (VioGraph or a
 * DoGraph) for one frame, and keeps what has to reach the full graph.
 *
 * Every change goes into the real-time graph immediately. The stager keeps
 * the net set of new measurements (a removed measurement is also dropped from
 * it, a merge renames it), which commit() later hands to the full graph
 * together with the post-BA values read from the real-time graph.
 *
 * Threading: one stager per solver thread (VO, each object), used only by
 * that thread during the parallel solves. The full graph is only passed to
 * commit(), which is called single-threaded once all solves have finished,
 * so the stager cannot reach the full graph while solves run.
 *
 * Graph contents only: solving (optimize) stays with the estimator.
 *
 * @tparam GRAPH a BaGraphStates<STATE> (VioGraph, DoGraph)
 */
template <typename GRAPH>
class GraphStager {
 public:
  GraphStager(GRAPH& graph, dyno::FrameId frame_id)
      : graph_(graph), frame_id_(frame_id) {}

  dyno::FrameId frameId() const { return frame_id_; }
  //! read access to the graph (changes go through the stager)
  const GRAPH& graph() const { return graph_; }

  /// Measurements (observations in the frame) for BA, all of the same frame
  void addMeasurements(const Frame::Ptr& frame, const dyno::TrackletIds& ids) {
    graph_.addMeasurements(frame, ids);
    const dyno::FrameId frame_id = frame->getFrameId();
    const dyno::ObjectId object_id = frame->getObjectId();
    measurements_.reserve(measurements_.size() + ids.size());
    for (const dyno::TrackletId id : ids) {
      measurements_.emplace_back(frame_id, id, object_id);
    }
  }

  void addMeasurements(const std::vector<dyno::KeypointIdentifier>& kpis) {
    graph_.addMeasurements(kpis);
    measurements_.insert(measurements_.end(), kpis.begin(), kpis.end());
  }

  /// New (or updated) landmark value. Its value reaches the full graph at
  /// commit, read from the graph after the BA.
  void setLandmark(dyno::TrackletId id, const dyno::Landmark& m) {
    graph_.setLandmark(id, m);
  }

  /// Removes a measurement from the graph and from the pending measurements
  bool removeMeasurement(const dyno::KeypointIdentifier& kpi) {
    dropPending(kpi);
    return graph_.removeMeasurement(kpi);
  }

  /// Merges landmark from_id into to_id in the graph and renames the pending
  /// measurements, so that later measurements and the commit only see to_id.
  /// A merge of two landmarks the full graph already holds will also need to
  /// be passed on at commit (not yet supported).
  bool mergeLandmark(dyno::TrackletId from_id, dyno::TrackletId to_id) {
    if (!graph_.mergeLandmark(from_id, to_id)) {
      return false;
    }
    for (dyno::KeypointIdentifier& kpi : measurements_) {
      if (kpi.trackletId() == from_id) {
        kpi = dyno::KeypointIdentifier(kpi.frameId(), to_id, kpi.objectId());
      }
    }
    return true;
  }

  //! net new measurements of this frame (also used for visualisation)
  const std::vector<dyno::KeypointIdentifier>& measurements() const {
    return measurements_;
  }

 protected:
  void dropPending(const dyno::KeypointIdentifier& kpi) {
    measurements_.erase(
        std::remove(measurements_.begin(), measurements_.end(), kpi),
        measurements_.end());
  }
  void dropPendingLandmark(dyno::TrackletId id) {
    measurements_.erase(
        std::remove_if(measurements_.begin(), measurements_.end(),
                       [id](const dyno::KeypointIdentifier& k) {
                         return k.trackletId() == id;
                       }),
        measurements_.end());
  }

  GRAPH& graph_;
  const dyno::FrameId frame_id_;
  std::vector<dyno::KeypointIdentifier> measurements_;
};

/// Stager of the VIO (static) graph
class VioStager : public GraphStager<VioGraph> {
 public:
  using GraphStager<VioGraph>::GraphStager;

  /// State of the frame (initial pose, and velocity on the IMU path)
  void initaliseState(ViFrame::Ptr frame, const gtsam::Pose3& X_W);
  void initaliseState(ViFrame::Ptr frame, const gtsam::Pose3& X_W,
                      const Velocity3& v_W);
  void initaliseState(ViFrame::Ptr frame, const PoseVelocity3& state_W);

  void setKeyframe();

  /// VioGraph::removeOutliers for the frame; the removed measurements are also
  /// dropped from the pending ones. Returns the number of inliers.
  size_t removeOutliers(ViFrame::Ptr frame,
                        std::vector<dyno::TrackletId>& tids_removed);

  /// Hands the frame's measurements to the full graph if the frame is a
  /// keyframe (single-threaded, after the parallel solves)
  void commit(FullGraph& full_graph) const;
};

/// Stager of one object's (DoGraph) graph
class DoStager : public GraphStager<DoGraph> {
 public:
  using GraphStager<DoGraph>::GraphStager;

  dyno::FrameId initaliseFrame(DoFrame::Ptr frame);
  void initaliseAnchorState(DoFrame::Ptr frame, const gtsam::Pose3& L_W);
  void initaliseStatePropagate(DoFrame::Ptr frame_j,
                               const dyno::Motion3ReferenceFrame& G_i_ij,
                               const gtsam::Pose3& X_W_j,
                               const gtsam::Pose3& X_W_i);
  void setKeyframe();

  /// DoGraph::removeOutliersByDetection; measurements of removed landmarks
  /// are also dropped from the pending ones. Landmark removals affect earlier
  /// (committed) measurements too: to be passed on once objects are in the
  /// full graph.
  size_t removeOutliersByDetection(const VioGraph& vio_graph);

  /// Objects are not in the full graph yet: nothing to hand over
  void commit(FullGraph& full_graph) const;
};

}  // namespace dyno2
