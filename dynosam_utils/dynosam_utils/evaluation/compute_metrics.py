"""Metric computation for DynoSAM results, independent of any plotting.

These functions are the single definition of the reported metrics. They were
extracted unchanged from the evaluators in evaluation_lib (CameraPoseEvaluator,
MotionErrorEvaluator), which now call them and only add matplotlib figures.
The HTML report (report.py) calls them directly.

Conventions (as in the evaluators):
  - trajectories are evo PoseTrajectory3D with frame ids as timestamps, already
    converted to the robotic convention by the evaluators' loaders;
  - rotation errors are in degrees, translation errors in metres;
  - RPE is over a delta of 1 frame.

The result dictionaries use the keys of evo's get_all_statistics()
(rmse, mean, median, std, min, max, sse) and the same nesting the evaluators
have always written to <prefix>_results.json:
  {"vo": {ape_translation, ape_rotation, rpe_translation, rpe_rotation},
   "objects": {j: {"motions_L": {ape_translation, ape_rotation},   # RME
                   "poses": {ape_translation, ape_rotation, rpe_translation, rpe_rotation}}}}
"""
from dataclasses import dataclass
from typing import Dict, Optional

from evo.core import metrics, trajectory

import dynosam_utils.evaluation.core.metrics as dyno_metrics
import dynosam_utils.evaluation.tools as tools
from dynosam_utils.evaluation.tools import common_entries


@dataclass
class PoseErrorSet:
    """APE and RPE (translation, rotation) between an estimate and its reference,
    after whatever association/alignment the caller documents."""
    traj_est: trajectory.PoseTrajectory3D
    traj_ref: trajectory.PoseTrajectory3D
    ape_trans: metrics.APE
    ape_rot: metrics.APE
    rpe_trans: metrics.RPE
    rpe_rot: metrics.RPE

    def statistics(self) -> Dict:
        return {
            "ape_translation": self.ape_trans.get_all_statistics(),
            "ape_rotation": self.ape_rot.get_all_statistics(),
            "rpe_translation": self.rpe_trans.get_all_statistics(),
            "rpe_rotation": self.rpe_rot.get_all_statistics(),
        }


@dataclass
class MotionErrorSet:
    """RME (paper: ME): object motion error expressed in the object frame using
    ground-truth object poses (see core.metrics.RME). Errors are per frame k,
    with rme_*.timestamps the frames."""
    rme_trans: dyno_metrics.RME
    rme_rot: dyno_metrics.RME

    def statistics(self) -> Dict:
        return {
            "ape_translation": self.rme_trans.get_all_statistics(),
            "ape_rotation": self.rme_rot.get_all_statistics(),
        }


def _ape_rpe(traj_est, traj_ref) -> PoseErrorSet:
    data = (traj_ref, traj_est)

    ape_trans = metrics.APE(metrics.PoseRelation.translation_part)
    ape_rot = metrics.APE(metrics.PoseRelation.rotation_angle_deg)
    rpe_trans = metrics.RPE(metrics.PoseRelation.translation_part,
                            1.0, metrics.Unit.frames, 0.0, False)
    rpe_rot = metrics.RPE(metrics.PoseRelation.rotation_angle_deg,
                          1.0, metrics.Unit.frames, 1.0, False)

    ape_trans.process_data(data)
    ape_rot.process_data(data)
    rpe_trans.process_data(data)
    rpe_rot.process_data(data)
    return PoseErrorSet(traj_est, traj_ref, ape_trans, ape_rot, rpe_trans, rpe_rot)


def camera_pose_errors(camera_traj, camera_traj_ref) -> PoseErrorSet:
    """Camera APE/RPE: associated by frame id, NO alignment (the estimate and
    ground truth share the first-frame-identity world frame)."""
    traj_est, traj_ref = tools.sync_and_align_trajectories(
        camera_traj, camera_traj_ref, do_alignment=False, correct_scale=False)
    return _ape_rpe(traj_est, traj_ref)


def object_pose_errors(object_traj, object_traj_ref) -> PoseErrorSet:
    """Object pose APE/RPE: associated by frame id, then the estimate is
    SE(3)-aligned to the ground truth per object (tools.sync_and_align_trajectories
    defaults)."""
    traj_est, traj_ref = tools.sync_and_align_trajectories(object_traj, object_traj_ref)
    traj_est.check()
    return _ape_rpe(traj_est, traj_ref)


def object_motion_errors(object_poses_traj_ref, object_motion_traj) -> Optional[MotionErrorSet]:
    """RME for one object from its ground-truth poses and estimated motions.
    Returns None when the trajectories cannot be associated (as before)."""
    data = (object_poses_traj_ref, object_motion_traj)
    rme_trans = dyno_metrics.RME(metrics.PoseRelation.translation_part)
    rme_rot = dyno_metrics.RME(metrics.PoseRelation.rotation_angle_deg)
    try:
        rme_trans.process_data(data)
        rme_rot.process_data(data)
    except trajectory.TrajectoryException:
        return None
    return MotionErrorSet(rme_trans, rme_rot)


def compute_results(camera_traj=None, camera_traj_ref=None,
                    object_poses_traj=None, object_poses_traj_ref=None,
                    object_motions_traj=None, object_motions_traj_ref=None) -> Dict:
    """Full results dictionary for one log prefix (same content as running
    MotionErrorEvaluator.process then CameraPoseEvaluator.process).
    Object trajectories are {object_id: PoseTrajectory3D}."""
    results: Dict = {}

    if object_motions_traj is not None and object_poses_traj is not None:
        # every object with an estimate and ground truth (motions or poses)
        results["objects"] = {}
        for object_id, _, _ in common_entries(object_motions_traj, object_motions_traj_ref):
            results["objects"][object_id] = {}
        for object_id, _, _ in common_entries(object_poses_traj, object_poses_traj_ref):
            results["objects"][object_id] = {}

        # RME needs ground-truth poses of the same object
        for object_id, motion_traj, _ in common_entries(object_motions_traj, object_motions_traj_ref):
            if object_id not in object_poses_traj_ref:
                continue
            errors = object_motion_errors(object_poses_traj_ref[object_id], motion_traj)
            if errors is not None:
                results["objects"][object_id]["motions_L"] = errors.statistics()

        for object_id, pose_traj, pose_traj_ref in common_entries(object_poses_traj, object_poses_traj_ref):
            results["objects"][object_id]["poses"] = object_pose_errors(pose_traj, pose_traj_ref).statistics()

    if camera_traj is not None:
        results["vo"] = camera_pose_errors(camera_traj, camera_traj_ref).statistics()

    return results
