/*
 *   Copyright (c) 2024 ACFR-RPG, University of Sydney, Jesse Morris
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

#pragma once

#include <gtsam/nonlinear/ISAM2Result.h>
#include <gtsam/nonlinear/ISAM2UpdateParams.h>

#include <mutex>

#include "dynosam/backend/Accessor.hpp"
#include "dynosam/backend/BackendDefinitions.hpp"
#include "dynosam/backend/BackendParams.hpp"
#include "dynosam_common/Types.hpp"
#include "dynosam_opt/Map.hpp"

// really this should be in a more 'core' file
#include "dynosam/common/SensorModels.hpp"
#include "dynosam/frontend/VisionImuOutputPacket.hpp"
#include "dynosam_opt/IncrementalOptimization.hpp"  // only for ErrorHandlingHooks

namespace dyno {

template <typename MAP>
struct MapTraits {
  using Map = MAP;
  using MeasurementType = typename Map::Measurement;
  using FrameNode = typename Map::FrameNodeT;
  using ObjectNode = typename Map::ObjectNodeT;
  using LandmarkNode = typename Map::LandmarkNodeT;

  using SharedFrameNode = typename Map::SharedFrameNodeT;
  using SharedObjectNode = typename Map::SharedObjectNodeT;
  using SharedLandmarkNode = typename Map::SharedLandmarkNodeT;
};

struct UpdateObservationParams {
  //! If true, vision related updated will backtrack to the start of a new
  //! tracklet and all the measurements to the graph should make false in batch
  //! case where we want to be explicit about which frames are added!
  bool do_backtrack = false;
  bool enable_debug_info = true;
  bool enable_incremental_detail = false;
};

/**
 * @brief Result of a static/dynamic point update by calling
 * Formulation<MAP>#updateStaticObservations or
 * Formulation<MAP>#updateDynamicObservations
 *
 * The objects affected per frame should be specified and any additional
 * paramters for the optimisation (i.e gtsam::ISAM2UpdateParams) can be set,
 * which will then be parsed to the optimiser by the BackendModule.
 *
 */
struct UpdateObservationResult {
  gtsam::FastMap<ObjectId, std::set<FrameId>>
      objects_affected_per_frame;  // per frame
  DebugInfo::Optional debug_info{};

  // Incremental interface
  gtsam::ISAM2UpdateParams isam_update_params;

  UpdateObservationResult() {}

  UpdateObservationResult(const UpdateObservationParams& update_params) {
    if (update_params.enable_debug_info) {
      this->debug_info = DebugInfo();
    }
  }

  void updateAffectedObject(FrameId frame_id, ObjectId object_id) {
    if (!objects_affected_per_frame.exists(object_id)) {
      objects_affected_per_frame.insert2(object_id, std::set<FrameId>{});
    }
    objects_affected_per_frame[object_id].insert(frame_id);
  }
};

template <typename MAP>
struct PointUpdateContext {
  using MapTraitsType = MapTraits<MAP>;

  typename MapTraitsType::SharedLandmarkNode lmk_node;
  typename MapTraitsType::SharedFrameNode frame_node_k_1;
  typename MapTraitsType::SharedFrameNode frame_node_k;

  //! Camera pose from measurement (or initial)
  gtsam::Pose3 X_k_measured;
  //! Camera pose from measurement (or initial)
  gtsam::Pose3 X_k_1_measured;

  //! When an update starts only a subset of the factors are provided to the
  //! update This value indicates the factor slot offset (ie the total graph
  //! size before any update)
  Slot starting_factor_slot = -1;

  //! If true then this frame is the first frame where a motion is available
  //! (i.e we have a pair of valid frames) e.g k-1 is the FIRST frame for this
  //! object and now, since we are at k, we can create a motion from k-1 to k
  bool is_starting_motion_frame{false};

  inline ObjectId getObjectId() const { return lmk_node->template objectId(); }
  inline TrackletId getTrackletId() const {
    return lmk_node->template trackletId();
  }
};

template <typename MAP>
struct ObjectUpdateContext {
  using MapTraitsType = MapTraits<MAP>;
  //! Frame that is part of the update context. Shared pointer to a frame node
  //! as defined by the Map type
  typename MapTraitsType::SharedFrameNode frame_node_k;
  //! Object that is part of the update context. Shared pointer to a object node
  //! as defined by the Map type
  typename MapTraitsType::SharedObjectNode object_node;
  //! Indicates that we have a valid motion pair from k-1 to k (this frame)
  //! and therefore k is at least the second frame for which this object has
  //! been consequatively tracked When this is false, it means that the frame
  //! k-1 (getFrameId() - 1u) did not track/observe this object and therfore no
  //! motion can be created between them. This happens on the first observation
  //! of this object.
  bool has_motion_pair{false};

  inline FrameId getFrameId() const { return frame_node_k->template frameId(); }
  inline ObjectId getObjectId() const {
    return object_node->template objectId();
  }
};

// forward declare
class BackendParams;

/**
 * @brief Metadata struct used for the Formulation::preUpdate hook.
 *
 */
struct PreUpdateData {
  //! Should be keyframe id
  FrameId frame_id;
  VisionImuPacket::ConstPtr input;

  PreUpdateData() {}
  PreUpdateData(FrameId _frame_id) : frame_id(_frame_id) {}
};

/**
 * @brief Metdata struct used for the Formulation::postUpdate hook.
 *
 */
struct PostUpdateData {
  FrameId frame_id;
  //! Result from constructing the factor-graph based on dynamic point
  //! observations
  UpdateObservationResult dynamic_update_result;
  //! Result from constructing the factor-graph based on static point
  //! observations
  UpdateObservationResult static_update_result;

  struct IncrementalResult {
    //! Result from the incremental update
    gtsam::ISAM2Result isam2;
    //! Current set of factors from the (incremental) smoother
    gtsam::NonlinearFactorGraph factors;
  };

  // TODO: batch result!!!

  //! Result from the optimiser after updating/optimising the lastest
  //! factor-graph Incremental result is set only if incremental optimisation
  //! used.
  std::optional<IncrementalResult> incremental_result = {};

  PostUpdateData() {}
  PostUpdateData(FrameId _frame_id) : frame_id(_frame_id) {}
};

/**
 * @brief Basic parameters for a Formulation.
 * Right now is just directly the BackendParams since there is lots of
 * cross-over, but later we may add formulation specific ones
 *
 */
struct FormulationParams : public BackendParams {
  FormulationParams() {}

  FormulationParams(const BackendParams& b) { FormulationParams::operator=(b); }

  FormulationParams& operator=(const BackendParams& b) {
    static_cast<BackendParams&>(*this) = b;
    return *this;
  }
};

struct FormulationLoggingParams {
  //! Suffix that is used when logging data from a formulation
  //! This is additional to the suffix specified in formulation params in case
  //! further nameing specificity is needed; this is mostly helpful during
  //! testing
  std::string logging_suffix;
};

class Camera;

/**
 * @brief Encapsulation of various sensor types, giving the Formulation access
 * to different models
 *
 */
struct Sensors {
  std::shared_ptr<Camera> camera;

  Sensors() {}
};

/**
 * @brief Helper function to log the full estimated state to file
 * using the provided logger and ground truth.
 *
 * Logs full object and camera trajectories for all 0...K as well as the full
 * temporal dynamic map and full static map.
 *
 * @param accessor Accessor::Ptr
 * @param logger BackendLogger&
 * @param ground_truth const std::optional<GroundTruthPacketMap>&
 */
void logFromAccessor(
    Accessor::Ptr accessor, BackendLogger& logger,
    const std::optional<GroundTruthPacketMap>& ground_truth = {});

/**
 * @brief Base accessor that does not know about any map type. Contains basic
 * logging functions, theta/graph access and access to the base Accessor.
 *
 */
class Formulation {
 public:
  DYNO_POINTER_TYPEDEFS(Formulation)

  Formulation(const FormulationParams& params, const NoiseModels& noise_models,
              const Sensors& sensors,
              const FormulationHooks& hooks = FormulationHooks());
  virtual ~Formulation() = default;

 protected:
  /**
   * @brief Creates the associated Accessor for the derived formulation. The
   * accessor will contain a pointer to This::theta_, so that when the values
   * are updated the accessor has access to the latest values.
   *
   * @param values const SharedFormulationData::Ptr&
   * @return Accessor::Ptr
   */
  virtual Accessor::Ptr createAccessor(
      const SharedFormulationData::Ptr& shared_data) const = 0;

 public:
  /**
   * @brief Defines the base name of this formulation. This name will appear as
   * part of the output logs and may be augmented with the
   * FormulationParams::suffix, if given. To get the fully qualified name (the
   * actual name that will appear in the logs), use
   * This::getFullyQualifiedName().
   *
   * @return std::string
   */
  virtual std::string loggerPrefix() const = 0;

  /**
   * @brief Get the current linearization point for this formulation. These
   * values can be updated after external optimisation and are constructed by
   * the derived formulation during update.
   *
   * @return gtsam::Values
   */
  gtsam::Values getTheta() const {
    std::lock_guard<std::mutex> lock(shared_data_->theta_mutex);
    return shared_data_->theta;
  }

  /**
   * @brief Sets the full set of theta values (overrides them). This is used
   * after external optimisation to update the values for the accessor which has
   * a internal reference (pointer) to theta.
   *
   * @param linearization const gtsam::Values&
   */
  void setTheta(const gtsam::Values& linearization);

  /**
   * @brief Updates and assigns new values to theta. This is used after external
   * optimisation to update the values for the accessor which has a internal
   * reference (pointer) to theta.
   *
   * @param linearization const gtsam::Values&
   */
  void updateTheta(const gtsam::Values& linearization);

  /** If a value exists in the current linearization */
  bool exists(gtsam::Key key) const;

  /**
   * @brief Gets the current graph associated with the current theta and
   * constructed by the derived formulation. Along theta, this should be used by
   * an external optimisation routine.
   *
   * @return const gtsam::NonlinearFactorGraph&
   */
  const gtsam::NonlinearFactorGraph& getGraph() const { return factors_; }

  /**
   * @brief Public fucntion to access the Accessor for the derived formulation.
   *
   * @return Accessor::Ptr
   */
  Accessor::Ptr accessorFromTheta() const;

  template <typename Derived>
  std::shared_ptr<Derived> derivedAccessor() const {
    if (!accessor_theta_) {
      accessorFromTheta();
    }
    CHECK(accessor_theta_);
    return std::dynamic_pointer_cast<Derived>(accessor_theta_);
  }

  const FormulationHooks& hooks() const { return shared_data_->hooks; }
  const NoiseModels& noiseModels() const { return noise_models_; }
  const Sensors& sensors() const { return sensors_; }
  const FormulationParams& params() const { return params_; }

  /**
   * @brief Custom gtsam::Key formatter for this formulation.
   * Defaults to DynosamKeyFormatter.
   *
   * @return gtsam::KeyFormatter
   */
  virtual gtsam::KeyFormatter formatter() const { return DynosamKeyFormatter; }

  inline std::string format(const gtsam::Key& key) const {
    return this->formatter()(key);
  }

  /**
   * @brief Get custom error handling hooks for this formulation.
   *
   * By default returns getDefaultILSErrorHandlingHooks();
   * Only sets error handling for ILS not for on failed object.
   *
   * @return ErrorHandlingHooks
   */
  virtual ErrorHandlingHooks getCustomErrorHooks() {
    return getDefaultILSErrorHandlingHooks();
  }

  /**
   * @brief Get the fully qualified name of this formulation which is derived
   * from the loggerPrefix and optionally the FormulationParams::suffix if
   * given.
   *
   * @return const std::string
   */
  const std::string getFullyQualifiedName() const {
    return fully_qualified_name_.value_or(setFullyQualifiedName());
  }

  /**
   * @brief Makes a logger using the fully-qualified name for this formulation.
   *
   * @return BackendLogger::UniquePtr
   */
  BackendLogger::UniquePtr makeFullyQualifiedLogger() const;

  /**
   * @brief Logs all frames and values to file using Accessor and BackendLogger.
   * The FormulationLoggingParams provides meta-data and ground truth
   * information for logging.
   *
   * @param backend_info const FormulationLoggingParams&
   */
  virtual void logBackendFromMap(const FormulationLoggingParams& backend_info);

  /**
   * @brief Pre update hook called in the RegularBackend after the map is
   * updated with new measurements but before new values/factors are constructed
   * from this formulation.
   *
   */
  virtual void preUpdate(const PreUpdateData&){};

  /**
   * @brief Post-update hook called in the RegulatBackend after graph
   * construction and optimization!
   *
   */
  virtual void postUpdate(const PostUpdateData&){};

 protected:
  const FormulationParams params_;
  const NoiseModels noise_models_;
  Sensors sensors_;
  gtsam::NonlinearFactorGraph factors_;
  //! For data shared with the accessor. Includes currently linearization
  //! (theta) and shared hook
  SharedFormulationData::Ptr shared_data_;

  mutable std::mutex mutex_;

 private:
  std::string setFullyQualifiedName() const;  // but isnt actually const ;)

 private:
  //! Full name of the formulation and accounts for the additional configuration
  //! from the FormulationParams
  mutable std::optional<std::string> fully_qualified_name_{std::nullopt};
  mutable Accessor::Ptr accessor_theta_;
};

/**
 * @brief Base class for a formulation that defines the structure and
 * implementation for a factor-graph based Dynamic SLAM solution. Derived
 * formulations construct the specific factor-graph which are solved
 * independandtly to the formulation. The formulation is responsible for the
 * construction of a single factor-graph with a single set of initial values and
 * has an associated Accessor which knows how to extract these values into a
 * common format. In the DynoSAM paper, this is referred to as the \mathbf{O}_k,
 * which is the output of the backend. See Accessor.hpp for more details.
 *
 * The base formulation manages all high-level book keeping associated with any
 * Dynamic SLAM factor graph and decided when points and objects should be added
 * to the graph in a general sense (e.g. points must be seen multiple times, has
 * this point already been added the graph in a general way). This is achieved
 * in two ways:
 * 1. Key virtual functions which provides the base formulation with some
 * knowledge of the dervied formulations actions and
 * 2. Access to the MAP which defines the structure of frames, objects and
 * points directly from measurements.
 *
 * At a high-level the formulation has the following functionalities:
 *  - Addition of odometry and pose priors
 *  - Static point updates (which adds factors and values for static points)
 *  - Dynamic point updates (which adds factors and values for dynamic points
 * AND dynamic objects).
 *
 * The derived class must implement the dynamicPointUpdateCallback and
 * objectUpdateContext pure-virtual functions and updated the
 * UpdateObservationResult,gtsam::Values and gtsam::NonlinearFactorGraph objects
 * based on the additional context that is parsed in. The context is build by
 * the base-formulation class as part of the high-level bookeeping and indicates
 * that this dynamic point/object has new observations associated with it and
 * therefore new values/factors should be added. The new values/factors will
 * eventually be added to the base-formualtions internal theta_ and factors_.
 * These virtual functions are called in the corresponding update static/dynamic
 * observation functions when the base class has determined new obsevrations
 * have occurned.
 *
 * @tparam MAP
 */
template <typename MAP>
class FormulationT : public Formulation {
 public:
  using Map = MAP;
  using This = FormulationT<Map>;
  using MapTraitsType = MapTraits<Map>;
  using MeasurementType = typename MapTraitsType::MeasurementType;

  using MeasurementTraits = measurement_traits<MeasurementType>;

  using PointUpdateContextType = PointUpdateContext<Map>;
  using ObjectUpdateContextType = ObjectUpdateContext<Map>;

  // TODO: delete
  //! We only have these specalised alias for backwards compatability
  //! We used to not have a base Accessor that was independant of the map type
  //! so we needed an alias like Accessor<MAP>. No longer!
  using AccessorType = Accessor;
  using AccessorTypePointer = Accessor::Ptr;

  DYNO_POINTER_TYPEDEFS(This)

  FormulationT(const FormulationParams& params, typename Map::Ptr map,
               const NoiseModels& noise_models, const Sensors& sensors,
               const FormulationHooks& hooks = FormulationHooks());
  virtual ~FormulationT() = default;

 protected:
  /**
   * @brief Virtual function to be implemented by derived class and indicates
   * that a specific landmark has new measurements and new values/factors should
   * be added. Details on the landmark to be updated are provied by the context.
   * In general, this is used to add projection/motion factors and initial
   * values for landmarks.
   *
   * This function is called when, for a frame k, a point has new measurements
   * (from the front-end) and the point is well-tracked (e.g has been seen at
   * least n times).
   *
   * If the point is new the gtsam::Values should be updated and
   * gtsam::NonlinearFactorGraph should be updated with new factors. Note that
   * the PointUpdateContextType is constructed in-terms of a MOTION so that
   * information is provided about the k-1 and k'th observation. In the case
   * that this point is first observed, this construction means that the point
   * has been seen twice (at k-1 and k).
   *
   * UpdateObservationResult MUST also be updated if a new value or factor is
   * added as this tells the base formulation that new information has been
   * added to the graph. The result is used to determine which object's to then
   * form a ObjectUpdateContextType for.
   *
   * This function should also set any internal logic to ensure that after a new
   * point has been initalised/added, isDynamicTrackletInMap returns true as
   * this is used internally.
   *
   * For all factor-graph construction functions, all functions additionally
   * return (via out-args) all new factors and values added during the function.
   * These new values/factors will ALSO be added to the internal
   * theta_/factors_. This allows the Formulation to be used for batch
   * optimisation, by accessing the full graph (getTheta(), getGraph()) or
   * incremental optimisation by updating the incremental optimser using just
   * the new values/factors returned from the update functions.
   *
   * NOTE all point update callbacks are triggered before any
   * objectUpdateContext, although the order is arbitrary.
   *
   *
   * @param context const PointUpdateContextType&
   * @param result UpdateObservationResult&
   * @param new_values gtsam::Values&
   * @param new_factors gtsam::NonlinearFactorGraph&
   */
  virtual void dynamicPointUpdateCallback(
      const PointUpdateContextType& context, UpdateObservationResult& result,
      gtsam::Values& new_values, gtsam::NonlinearFactorGraph& new_factors) = 0;

  /**
   * @brief Virtual function to be implemented by derived class and indicates
   * that a specific object j and time-step k has been observed and its dynamic
   * points updated in the graph, and associated values/factors should be added.
   * Details on the object to be updated are provied by the context. In general,
   * this is used to add smoothing factors and initial values for object
   * motion/pose.
   *
   * This function is called when, for a frame k, the object has been seen at
   * least m times and there is at least n points on this object that have new
   * values/factors since the last iteration (as determined by the
   * UpdateObservationResult from dynamicPointUpdateCallback).
   *
   * NOTE this function is called independanly for all objects and is triggered
   * after all dynamicPointUpdateCallback's been called.
   *
   * @param context const ObjectUpdateContextType& context
   * @param result UpdateObservationResult&
   * @param new_values gtsam::Values&
   * @param new_factors gtsam::NonlinearFactorGraph&
   */
  virtual void objectUpdateContext(
      const ObjectUpdateContextType& context, UpdateObservationResult& result,
      gtsam::Values& new_values, gtsam::NonlinearFactorGraph& new_factors) = 0;

  /**
   * @brief Virtual function to be implemented by derived class and indicates
   * that the specified landmark exists within the graph already. This is used
   * as part of the internal bookeeping.
   *
   * @param lmk_node typename MapTraitsType::SharedLandmarkNode&. Pointer to a
   * landmark node.
   * @return true
   * @return false
   */
  virtual bool isDynamicTrackletInMap(
      const typename MapTraitsType::SharedLandmarkNode& lmk_node) const = 0;

 public:
  /**
   * @brief Get the map used by the formulation
   *
   * @return Map::Ptr
   */
  typename Map::Ptr map() const { return map_; }

  void addFactor(gtsam::NonlinearFactorGraph& new_factors,
                 gtsam::NonlinearFactor::shared_ptr factor);

  template <typename V>
  void addValue(gtsam::Values& new_values, const V& value, gtsam::Key key);

  /**
   * @brief Updates the static-point part of the factor graph for frame k.
   * This contains all the bookeeping logic to update the factor graph with
   * static points.
   *
   * @param frame_id_k FrameId
   * @param new_values gtsam::Values&
   * @param new_factors gtsam::NonlinearFactorGraph&
   * @param update_params const UpdateObservationParams&
   * @return UpdateObservationResult
   */
  virtual UpdateObservationResult updateStaticObservations(
      FrameId frame_id_k, gtsam::Values& new_values,
      gtsam::NonlinearFactorGraph& new_factors,
      const UpdateObservationParams& update_params) = 0;

  /**
   * @brief Updates the dyanmic-point part of the factor graph for frame k.
   * This contains all the big-boi bookeeping logic to update the factor graph
   * with dyanmic points and objects. This is where the virtual
   * dynamicPointUpdateCallback and objectUpdateContext functions are called.
   *
   * This function is also virtual to allow a more custom implementation if
   * necessary.
   *
   * @param frame_id_k
   * @param new_values
   * @param new_factors
   * @param update_params
   * @return UpdateObservationResult
   */
  virtual UpdateObservationResult updateDynamicObservations(
      FrameId frame_id_k, gtsam::Values& new_values,
      gtsam::NonlinearFactorGraph& new_factors,
      const UpdateObservationParams& update_params);

  gtsam::Pose3 getInitialOrLinearizedSensorPose(FrameId frame_id) const;

 protected:
  void clearGraph() { factors_.resize(0); }

 protected:
  typename Map::Ptr map_;
  //! the set of (static related) values managed by this updater. Allows
  //! checking if values have already been added over successive function calls
  gtsam::FastMap<gtsam::Key, bool> is_other_values_in_map;

 private:
};

}  // namespace dyno

#include "dynosam/backend/Formulation-impl.hpp"
