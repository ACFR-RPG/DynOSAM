#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <vector>

#include "dynosam2/estimator/DoGraph.hpp"
#include "dynosam2/estimator/FullGraph.hpp"
#include "dynosam2/estimator/VioGraph.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_opt/Map.hpp"  // UnorderedFlatSet

namespace dyno2 {

/**
 * @brief The net set of new measurements a GraphStager will hand to the full
 * graph at commit, as measurement ids (KeypointIdentifier).
 *
 * Two indexes, always holding the same measurements:
 *  - measurements_: the set itself. Adding, removing (the common edit: outlier
 *    removal) and lookup are O(1).
 *  - by_landmark_: landmark -> frames it is measured at. Lets a merge or the
 *    removal of a whole landmark touch only that landmark's measurements (at
 *    most one per window frame) instead of scanning the set.
 * Only the methods below change them, which keeps them in step.
 *
 * All measurements belong to one graph and so share one object id (set by the
 * first add, checked on every later one).
 */
class PendingMeasurements {
 public:
  /// Adds a measurement. False if it is already pending.
  bool add(const dyno::KeypointIdentifier& kpi);

  /// Removes a measurement. False if it was not pending.
  bool remove(const dyno::KeypointIdentifier& kpi);

  /// Removes every measurement of a landmark. Returns how many were removed.
  size_t removeLandmark(dyno::TrackletId tid);

  /// Merge: the measurements of landmark from_id become measurements of
  /// to_id. Same rule as Map::mergeLandmark: refused (false, nothing changed)
  /// if from_id == to_id or both are measured at the same frame. True
  /// otherwise, including when from_id has nothing pending.
  bool renameLandmark(dyno::TrackletId from_id, dyno::TrackletId to_id);

  bool contains(const dyno::KeypointIdentifier& kpi) const;
  //! number of pending measurements of a landmark
  size_t count(dyno::TrackletId tid) const;
  size_t size() const { return measurements_.size(); }
  bool empty() const { return measurements_.empty(); }

  /// The measurements as a list, in no particular order (built on each call:
  /// used at commit and for visualisation)
  std::vector<dyno::KeypointIdentifier> toVector() const;

 private:
  UnorderedFlatSet<dyno::KeypointIdentifier,
                   std::hash<dyno::KeypointIdentifier>,
                   std::equal_to<dyno::KeypointIdentifier>>
      measurements_;
  UnorderedFlatMap<dyno::TrackletId, std::vector<dyno::FrameId>> by_landmark_;
  //! object id shared by all measurements (unset until the first add)
  std::optional<dyno::ObjectId> object_id_;
};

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
    for (const dyno::TrackletId id : ids) {
      pending_.add(dyno::KeypointIdentifier(frame_id, id, object_id));
    }
  }

  void addMeasurements(const std::vector<dyno::KeypointIdentifier>& kpis) {
    graph_.addMeasurements(kpis);
    for (const dyno::KeypointIdentifier& kpi : kpis) {
      pending_.add(kpi);
    }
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
    // the pending measurements are a subset of the graph's, so a merge the
    // graph accepted cannot conflict here
    const bool renamed = pending_.renameLandmark(from_id, to_id);
    CHECK(renamed);
    return true;
  }

  //! net new measurements of this frame (built on each call; used at commit
  //! and for visualisation)
  std::vector<dyno::KeypointIdentifier> measurements() const {
    return pending_.toVector();
  }

 protected:
  void dropPending(const dyno::KeypointIdentifier& kpi) {
    pending_.remove(kpi);
  }
  void dropPendingLandmark(dyno::TrackletId id) { pending_.removeLandmark(id); }

  GRAPH& graph_;
  const dyno::FrameId frame_id_;
  //! net new measurements, handed to the full graph at commit
  PendingMeasurements pending_;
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
