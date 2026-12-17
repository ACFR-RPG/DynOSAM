"""Interactive HTML report (+ machine-readable metrics) for one DynoSAM results folder.

Usage (after sourcing the workspace):

    python3 -m dynosam_utils.evaluation.report <results_folder>

Writes into <results_folder>:
  - metrics.json : {prefix: results}, results being the same dictionary the
                   DatasetEvaluator writes to <prefix>_results.json
                   (vo / objects APE, RPE, RME), from compute_metrics.
  - report.html  : self-contained (works offline) interactive report: metric
                   tables, 3D trajectories, per-frame errors and timing.

Metric definitions live in compute_metrics (shared with the evaluators in
evaluation_lib); this module only calls them and draws their outputs.
Trajectories are shown as the evaluators hold them (robotic convention: z up,
x forward), with frame ids as the time axis.
"""
import argparse
import html
import json
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional


def _use_headless_backend_if_needed():
    """evo selects its matplotlib backend from ~/.evo/settings.json on import
    (QtAgg in the dev container), which fails without a display. evaluation_lib
    imports evo plotting, so switch evo to Agg before anything imports it."""
    if not os.environ.get("DISPLAY"):
        from evo.tools.settings import SETTINGS
        SETTINGS.plot_backend = "Agg"


_use_headless_backend_if_needed()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

import dynosam_utils.evaluation.compute_metrics as compute_metrics  # noqa: E402
import dynosam_utils.evaluation.evaluation_lib as eval_lib  # noqa: E402
from dynosam_utils.evaluation.filesystem_utils import (  # noqa: E402
    DataFiles, search_for_results_prefixes)

log = logging.getLogger("dynosam_report")

# Palette (dataviz reference palette, light mode). Estimates use series blue,
# ground truth a neutral dashed gray so "reference" never competes with data.
COLOUR_EST = "#257de0"
COLOUR_GT = "#8a8a8a"
COLOUR_TEXT = "#191919"
COLOUR_TEXT_2 = "#666666"
COLOUR_GRID = "#e6e6e6"
# Map matching: long-range re-finds take the next categorical slot (orange);
# re-finds within the VIO window and the map stay neutral and recessive
COLOUR_MATCH_OUTSIDE = "#f47230"
COLOUR_MATCH_INSIDE = "#b0b0b0"
COLOUR_MAP = "#c8c8c8"
MAP_MATCHING_LOG = "dynosam2_map_matching_log.csv"
MAX_MAP_POINTS_SHOWN = 20000


# --------------------------------------------------------------------------
# Evaluation: load logs with the existing evaluators, metrics from compute_metrics
# --------------------------------------------------------------------------

@dataclass
class PrefixEvaluation:
    """Outputs of the existing evaluators for one log prefix (e.g. dynosam2_full)."""
    prefix: str
    results: Dict = field(default_factory=dict)
    error: Optional[str] = None
    camera_eval: Optional[eval_lib.CameraPoseEvaluator] = None
    motion_eval: Optional[eval_lib.MotionErrorEvaluator] = None


def evaluate_prefix(results_folder: str, prefix: str) -> PrefixEvaluation:
    out = PrefixEvaluation(prefix)
    try:
        # Load the logs with the existing evaluators (CSV parsing and the
        # conversion to robotic convention), then compute metrics without plotting
        dataset_evaluator = eval_lib.DatasetEvaluator(results_folder)
        data_files = DataFiles(prefix, results_folder)
        out.camera_eval = dataset_evaluator.create_camera_pose_evaluator(data_files)
        out.motion_eval = dataset_evaluator.create_motion_error_evaluator(data_files)

        camera, motion = out.camera_eval, out.motion_eval
        out.results = compute_metrics.compute_results(
            camera_traj=camera.camera_pose_traj if camera else None,
            camera_traj_ref=camera.camera_pose_traj_ref if camera else None,
            object_poses_traj=motion.object_poses_traj if motion else None,
            object_poses_traj_ref=motion.object_poses_traj_ref if motion else None,
            object_motions_traj=motion.object_motion_traj if motion else None,
            object_motions_traj_ref=motion.object_motion_traj_ref if motion else None)
    except Exception as e:  # keep going: a broken prefix should not block the report
        import traceback
        log.warning(f"Evaluation failed for prefix {prefix}:\n{traceback.format_exc()}")
        out.error = f"{type(e).__name__}: {e}"
    return out


def object_motion_errors_by_object(motion_eval: eval_lib.MotionErrorEvaluator) -> Dict:
    """{object_id: MotionErrorSet} for every object with ground-truth poses."""
    errors = {}
    for object_id, motion_traj in motion_eval.object_motion_traj.items():
        if object_id not in motion_eval.object_poses_traj_ref:
            continue
        e = compute_metrics.object_motion_errors(motion_eval.object_poses_traj_ref[object_id], motion_traj)
        if e is not None:
            errors[object_id] = e
    return errors


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _style(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15, color=COLOUR_TEXT)),
        height=height, margin=dict(l=60, r=20, t=50, b=50),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif",
                  size=12, color=COLOUR_TEXT_2),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"),
    )
    fig.update_xaxes(gridcolor=COLOUR_GRID, zeroline=False, linecolor=COLOUR_GRID)
    fig.update_yaxes(gridcolor=COLOUR_GRID, zeroline=False, linecolor=COLOUR_GRID)
    return fig


def _style_3d(fig: go.Figure, title: str) -> go.Figure:
    axis = dict(backgroundcolor="white", gridcolor=COLOUR_GRID, showbackground=True)
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15, color=COLOUR_TEXT)),
        height=600, margin=dict(l=0, r=0, t=50, b=0), paper_bgcolor="white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif",
                  size=12, color=COLOUR_TEXT_2),
        scene=dict(aspectmode="data", xaxis=dict(title="x [m]", **axis),
                   yaxis=dict(title="y [m]", **axis), zaxis=dict(title="z [m]", **axis)),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right"),
    )
    return fig


def _trajectory_trace(traj, name, frames, est: bool, legendgroup=None, showlegend=True):
    xyz = traj.positions_xyz
    return go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", name=name,
        legendgroup=legendgroup, showlegend=showlegend,
        line=dict(color=COLOUR_EST if est else COLOUR_GT, width=4 if est else 3,
                  dash="solid" if est else "dash"),
        customdata=np.asarray(frames),
        hovertemplate=f"{name}<br>k=%{{customdata:.0f}}<br>"
                      "x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<extra></extra>")


def camera_trajectory_figure(est, ref) -> go.Figure:
    fig = go.Figure([
        _trajectory_trace(ref, "Ground truth", ref.timestamps, est=False),
        _trajectory_trace(est, "Estimate", est.timestamps, est=True),
    ])
    return _style_3d(fig, "Camera trajectory")


def object_trajectory_figure(motion_eval: eval_lib.MotionErrorEvaluator,
                             camera_est=None) -> go.Figure:
    """All objects, estimate vs ground truth. Identity is via legend groups and
    hover (click a legend entry to toggle an object), not via colour."""
    traces = []
    if camera_est is not None:
        traces.append(go.Scatter3d(
            x=camera_est.positions_xyz[:, 0], y=camera_est.positions_xyz[:, 1],
            z=camera_est.positions_xyz[:, 2], mode="lines", name="Camera (estimate)",
            line=dict(color=COLOUR_TEXT_2, width=2), hoverinfo="skip"))
    for object_id, traj in sorted(motion_eval.object_poses_traj.items()):
        group = f"j{object_id}"
        ref = motion_eval.object_poses_traj_ref.get(object_id)
        if ref is not None:
            traces.append(_trajectory_trace(ref, f"j={object_id} GT", ref.timestamps,
                                            est=False, legendgroup=group, showlegend=False))
        traces.append(_trajectory_trace(traj, f"j={object_id}", traj.timestamps,
                                        est=True, legendgroup=group))
    return _style_3d(go.Figure(traces), "Object trajectories (solid: estimate, dashed: ground truth)")


def per_frame_figure(frames, values, title, y_title) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=frames, y=values, mode="lines", line=dict(color=COLOUR_EST, width=2),
        name=y_title, hovertemplate="k=%{x:.0f}<br>%{y:.4f}<extra></extra>"))
    fig = _style(fig, title, height=320)
    fig.update_xaxes(title="frame k")
    fig.update_yaxes(title=y_title, rangemode="tozero")
    fig.update_layout(showlegend=False)
    return fig


def object_rme_figure(rme_by_object: Dict, part: str, title: str, y_title: str) -> Optional[go.Figure]:
    """Per-frame RME for one object at a time, chosen from a dropdown."""
    object_ids = sorted(rme_by_object.keys())
    if not object_ids:
        return None
    fig = go.Figure()
    for i, object_id in enumerate(object_ids):
        rme = getattr(rme_by_object[object_id], part)
        fig.add_trace(go.Scatter(
            x=rme.timestamps, y=rme.error, mode="lines+markers", visible=(i == 0),
            line=dict(color=COLOUR_EST, width=2), marker=dict(size=4),
            name=f"j={object_id}", hovertemplate="k=%{x:.0f}<br>%{y:.4f}<extra></extra>"))
    buttons = [dict(label=f"object j={object_id}", method="update",
                    args=[{"visible": [k == i for k in range(len(object_ids))]}])
               for i, object_id in enumerate(object_ids)]
    fig = _style(fig, title, height=340)
    fig.update_layout(showlegend=False, updatemenus=[dict(
        buttons=buttons, x=1, xanchor="right", y=1.18, yanchor="top")])
    fig.update_xaxes(title="frame k")
    fig.update_yaxes(title=y_title, rangemode="tozero")
    return fig


def object_summary_bar(rows: List[Dict], key: str, title: str, x_title: str) -> Optional[go.Figure]:
    rows = [r for r in rows if r.get(key) is not None]
    if not rows:
        return None
    labels = [f"j={r['object']}" for r in rows]
    fig = go.Figure(go.Bar(
        x=[r[key] for r in rows], y=labels, orientation="h",
        marker=dict(color=COLOUR_EST, cornerradius=4),
        hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig = _style(fig, title, height=max(220, 28 * len(rows) + 90))
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_xaxes(title=x_title, rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    return fig


def timing_figures(samples_csv: str) -> List[go.Figure]:
    """Distribution of every [ms] timer, sorted by median, plus the per-frame
    total (slam.spin) over time."""
    df = pd.read_csv(samples_csv)
    ms = df[df["unit"] == "ms"]
    figures = []
    if not ms.empty:
        order = ms.groupby("label")["value"].median().sort_values(ascending=True).index
        fig = go.Figure()
        for label in order:
            values = ms.loc[ms["label"] == label, "value"]
            fig.add_trace(go.Box(
                x=values, name=label.replace(" [ms]", ""), orientation="h",
                marker=dict(color=COLOUR_EST, size=3), line=dict(width=1.5),
                boxpoints=False, showlegend=False))
        fig = _style(fig, "Timing per module (last 1000 samples per timer)",
                     height=max(400, 22 * len(order) + 100))
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title="time [ms]", rangemode="tozero")
        figures.append(fig)

    spin = df[df["label"] == "slam.spin [ms]"]
    if not spin.empty:
        fig = per_frame_figure(spin["sample_index"], spin["value"],
                               "Per-frame pipeline time (slam.spin)", "time [ms]")
        fig.update_xaxes(title="sample index (≈ frame)")
        figures.append(fig)
    return figures


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def _stat(stats: Optional[Dict], name: str):
    if not stats or name not in stats:
        return None
    value = stats[name]
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else value


def camera_rows(results: Dict) -> List[List]:
    vo = results.get("vo")
    if not vo:
        return []
    rows = []
    for key, label, unit in [("ape_translation", "APE translation", "m"),
                             ("ape_rotation", "APE rotation", "deg"),
                             ("rpe_translation", "RPE translation (1 frame)", "m"),
                             ("rpe_rotation", "RPE rotation (1 frame)", "deg")]:
        s = vo.get(key)
        rows.append([label, unit] + [_stat(s, n) for n in ("rmse", "mean", "median", "max")])
    return rows


def object_rows(results: Dict) -> List[Dict]:
    rows = []
    for object_id, obj in sorted(results.get("objects", {}).items(), key=lambda kv: int(kv[0])):
        motions = obj.get("motions_L", {})
        poses = obj.get("poses", {})
        rows.append({
            "object": object_id,
            "ground_truth": obj.get("ground_truth", True),
            "rme_t": _stat(motions.get("ape_translation"), "mean"),
            "rme_r": _stat(motions.get("ape_rotation"), "mean"),
            "pose_ape_t": _stat(poses.get("ape_translation"), "rmse"),
            "pose_ape_r": _stat(poses.get("ape_rotation"), "rmse"),
        })
    return rows


def _fmt(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, (int, np.integer)):
        return str(value)
    return f"{value:.4f}"


def html_table(header: List[str], rows: List[List]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(
        f"<td>{html.escape(c) if isinstance(c, str) else _fmt(c)}</td>" for c in row) + "</tr>"
        for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

PAGE_CSS = """
body { font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; color: #191919;
       margin: 0; background: #fafafa; }
header { padding: 20px 32px 8px; background: white; border-bottom: 1px solid #e6e6e6; }
header h1 { margin: 0 0 4px; font-size: 20px; }
header p { margin: 0; color: #666; font-size: 13px; }
nav { padding: 8px 32px; background: white; border-bottom: 1px solid #e6e6e6;
      position: sticky; top: 0; z-index: 10; font-size: 13px; }
nav a { margin-right: 16px; color: #257de0; text-decoration: none; }
main { padding: 16px 32px 48px; max-width: 1400px; }
section { background: white; border: 1px solid #e6e6e6; border-radius: 8px;
          padding: 16px 20px; margin: 16px 0; }
h2 { font-size: 17px; margin: 0 0 12px; }
h3 { font-size: 14px; margin: 20px 0 8px; color: #444; }
.note { color: #666; font-size: 12px; margin: 4px 0 12px; }
.error { color: #b3261e; font-family: monospace; white-space: pre-wrap; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0; }
th, td { padding: 4px 12px; border-bottom: 1px solid #eee; text-align: right; }
th { color: #666; font-weight: 600; }
td:first-child, th:first-child { text-align: left; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 12px; }
.grid > * { min-width: 0; }
.plotly-graph-div { width: 100% !important; }
pre { background: #f4f4f4; padding: 8px 12px; border-radius: 6px; font-size: 12px;
      overflow-x: auto; }
"""


class Page:
    def __init__(self):
        self._parts: List[str] = []
        self._nav: List[str] = []
        self._plotlyjs_included = False

    def figure(self, fig: Optional[go.Figure]) -> str:
        if fig is None:
            return ""
        # plotly.js is embedded once (first figure) so the file works offline
        include = not self._plotlyjs_included
        self._plotlyjs_included = True
        return fig.to_html(full_html=False, include_plotlyjs=include,
                           config={"displaylogo": False, "responsive": True})

    def section(self, anchor: str, title: str, body: str):
        self._nav.append(f'<a href="#{anchor}">{html.escape(title)}</a>')
        self._parts.append(f'<section id="{anchor}"><h2>{html.escape(title)}</h2>{body}</section>')

    def render(self, title: str, subtitle: str) -> str:
        return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
                f"<title>{html.escape(title)}</title><style>{PAGE_CSS}</style></head><body>"
                f"<header><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></header>"
                f"<nav>{''.join(self._nav)}</nav><main>{''.join(self._parts)}</main>"
                # plotly sizes a chart on first render, before the CSS grid has
                # settled; a resize makes the responsive charts fit their cells
                "<script>window.addEventListener('load', () => "
                "window.dispatchEvent(new Event('resize')));</script></body></html>")


def prefix_section(page: Page, evaluation: PrefixEvaluation):
    prefix = evaluation.prefix
    body = []
    if evaluation.error:
        body.append(f"<p class='error'>Evaluation failed: {html.escape(evaluation.error)}</p>")

    # Camera
    cam_rows = camera_rows(evaluation.results)
    if cam_rows:
        body.append("<h3>Camera</h3>")
        body.append("<p class='note'>Associated by frame id, no alignment "
                    "(as CameraPoseEvaluator). Rotation in degrees.</p>")
        body.append(html_table(["metric", "unit", "rmse", "mean", "median", "max"], cam_rows))
    if evaluation.camera_eval is not None:
        try:
            errors = compute_metrics.camera_pose_errors(
                evaluation.camera_eval.camera_pose_traj, evaluation.camera_eval.camera_pose_traj_ref)
            frames = errors.traj_est.timestamps
            err_t, err_r = errors.ape_trans.error, errors.ape_rot.error
            body.append(page.figure(camera_trajectory_figure(errors.traj_est, errors.traj_ref)))
            body.append("<div class='grid'>")
            body.append(page.figure(per_frame_figure(frames, err_t, "Camera APE translation", "error [m]")))
            body.append(page.figure(per_frame_figure(frames, err_r, "Camera APE rotation", "error [deg]")))
            body.append("</div>")
        except Exception as e:
            body.append(f"<p class='error'>Camera plots failed: {html.escape(str(e))}</p>")

    # Objects
    obj_rows = object_rows(evaluation.results)
    no_gt = [r["object"] for r in obj_rows if not r["ground_truth"]]
    obj_rows = [r for r in obj_rows if r["ground_truth"]]
    if no_gt:
        body.append("<h3>Objects</h3>")
        body.append("<p class='note'>No object ground truth for "
                    + html.escape(", ".join(f"j={j}" for j in no_gt))
                    + " (logged ground truth is all identity): no object metrics.</p>")
    if obj_rows:
        body.append("<h3>Objects</h3>")
        body.append("<p class='note'>RME: motion error expressed in the object frame using "
                    "ground-truth poses (paper ME), mean over frames. Pose APE: after per-object "
                    "sync and alignment (as MotionErrorEvaluator), rmse.</p>")
        body.append(html_table(
            ["object", "RME t [m]", "RME r [deg]", "pose APE t [m]", "pose APE r [deg]"],
            [[f"j={r['object']}", r["rme_t"], r["rme_r"], r["pose_ape_t"], r["pose_ape_r"]]
             for r in obj_rows]))
        body.append("<div class='grid'>")
        body.append(page.figure(object_summary_bar(obj_rows, "rme_t", "RME translation per object (mean)", "error [m]")))
        body.append(page.figure(object_summary_bar(obj_rows, "rme_r", "RME rotation per object (mean)", "error [deg]")))
        body.append("</div>")
    if evaluation.motion_eval is not None:
        try:
            camera_est = None
            if evaluation.camera_eval is not None:
                camera_est = evaluation.camera_eval.camera_pose_traj
            body.append(page.figure(object_trajectory_figure(evaluation.motion_eval, camera_est)))
            rme = object_motion_errors_by_object(evaluation.motion_eval)
            body.append("<div class='grid'>")
            body.append(page.figure(object_rme_figure(rme, "rme_trans", "Object RME translation per frame", "error [m]")))
            body.append(page.figure(object_rme_figure(rme, "rme_rot", "Object RME rotation per frame", "error [deg]")))
            body.append("</div>")
        except Exception as e:
            body.append(f"<p class='error'>Object plots failed: {html.escape(str(e))}</p>")

    page.section(prefix, prefix, "".join(body))


# --------------------------------------------------------------------------
# VIO map matching (dynosam2_map_matching_log.csv)
# --------------------------------------------------------------------------

def _robot_convention_points(points_cv: np.ndarray) -> np.ndarray:
    """Points (N x 3) from the estimation frame (OpenCV convention) to the
    robotic convention the trajectories are shown in."""
    from dynosam_utils.evaluation.tools import camera_coordinate_to_world
    transform = camera_coordinate_to_world()
    return points_cv @ transform[:3, :3].T + transform[:3, 3]


def _link_segments(links: pd.DataFrame, position_of: Dict[int, np.ndarray]):
    """x, y, z lists of line segments (None-separated) from each matching
    keyframe to each keyframe it links to."""
    xs, ys, zs = [], [], []
    for row in links.itertuples():
        a, b = position_of.get(int(row.frame_id)), position_of.get(int(row.linked_keyframe))
        if a is None or b is None:
            continue
        xs += [a[0], b[0], None]
        ys += [a[1], b[1], None]
        zs += [a[2], b[2], None]
    return xs, ys, zs


def map_matching_section(page: Page, results_folder: str,
                         evaluations: List[PrefixEvaluation]):
    matching_csv = os.path.join(results_folder, MAP_MATCHING_LOG)
    if not os.path.isfile(matching_csv):
        return
    body = []
    try:
        matching = pd.read_csv(matching_csv)
        refound = matching[matching.tracklet_id >= 0]
        per_keyframe = matching.groupby("frame_id")
        # links: one per (keyframe, linked keyframe), with how many landmarks
        links = (refound.groupby(["frame_id", "linked_keyframe"])
                 .agg(num_landmarks=("tracklet_id", "size"),
                      outside_window=("outside_window", "max")).reset_index())

        # summary
        num_keyframes = per_keyframe.ngroups
        num_empty = int((per_keyframe.tracklet_id.max() < 0).sum())
        num_outside = int(refound.outside_window.sum())
        body.append("<p class='note'>From " + MAP_MATCHING_LOG + ": every keyframe where "
                    "matching ran. A re-found landmark links its keyframe to the oldest "
                    "matching keyframe that observed it; <b>outside window</b> = that keyframe "
                    "had left the VIO window (a long-range re-find).</p>")
        body.append(html_table(
            ["keyframes matched", "found nothing", "landmarks re-found",
             "of which outside window", "links"],
            [[num_keyframes, num_empty, len(refound), num_outside, len(links)]]))

        # re-found landmarks per keyframe, by inside / outside the window
        counts = (refound.groupby(["frame_id", "outside_window"]).size()
                  .unstack(fill_value=0).reindex(sorted(per_keyframe.groups), fill_value=0))
        bar = go.Figure()
        for outside, name, colour in [(0, "within window", COLOUR_MATCH_INSIDE),
                                      (1, "outside window", COLOUR_MATCH_OUTSIDE)]:
            values = counts[outside] if outside in counts else np.zeros(len(counts))
            bar.add_bar(x=counts.index, y=values, name=name, marker_color=colour,
                        hovertemplate="k=%{x:.0f}<br>%{y} re-found<extra>" + name + "</extra>")
        bar = _style(bar, "Landmarks re-found per keyframe", height=320)
        bar.update_layout(barmode="stack", bargap=0.1)
        bar.update_xaxes(title="frame k")
        bar.update_yaxes(title="landmarks", rangemode="tozero")

        # 3D: the final camera trajectory with the links; map hidden until
        # its legend entry is clicked
        camera = next((e.camera_eval.camera_pose_traj for e in evaluations
                       if e.prefix.endswith("_full") and e.camera_eval is not None), None)
        if camera is None:
            camera = next((e.camera_eval.camera_pose_traj for e in evaluations
                           if e.camera_eval is not None), None)
        traces = []
        if camera is not None:
            xyz = camera.positions_xyz
            frames = np.asarray(camera.timestamps).astype(int)
            position_of = {int(k): xyz[i] for i, k in enumerate(frames)}
            traces.append(go.Scatter3d(
                x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", name="Camera",
                line=dict(color=COLOUR_EST, width=3), customdata=frames,
                hovertemplate="k=%{customdata}<extra>Camera</extra>"))
            for outside, name, colour, width in [(0, "links within window", COLOUR_MATCH_INSIDE, 2),
                                                 (1, "links outside window", COLOUR_MATCH_OUTSIDE, 3)]:
                x, y, z = _link_segments(links[links.outside_window == outside], position_of)
                if x:
                    traces.append(go.Scatter3d(x=x, y=y, z=z, mode="lines", name=name,
                                               line=dict(color=colour, width=width),
                                               hoverinfo="skip"))
        map_csv = next((os.path.join(results_folder, f"{e.prefix}_map_points_log.csv")
                        for e in evaluations if e.prefix.endswith("_full")), None)
        if map_csv and os.path.isfile(map_csv):
            map_points = pd.read_csv(map_csv)
            map_points = map_points[map_points.object_id == 0].drop_duplicates("tracklet_id")
            xyz_map = _robot_convention_points(
                map_points[["x_world", "y_world", "z_world"]].to_numpy())
            is_refound = map_points.tracklet_id.isin(refound.tracklet_id).to_numpy()
            shown = np.flatnonzero(~is_refound)
            if len(shown) > MAX_MAP_POINTS_SHOWN:
                shown = np.random.default_rng(0).choice(shown, MAX_MAP_POINTS_SHOWN, replace=False)
            traces.append(go.Scatter3d(
                x=xyz_map[shown, 0], y=xyz_map[shown, 1], z=xyz_map[shown, 2],
                mode="markers", name=f"map ({len(map_points)} landmarks)",
                marker=dict(size=1.5, color=COLOUR_MAP), hoverinfo="skip",
                visible="legendonly"))
            traces.append(go.Scatter3d(
                x=xyz_map[is_refound, 0], y=xyz_map[is_refound, 1], z=xyz_map[is_refound, 2],
                mode="markers", name=f"re-found landmarks ({int(is_refound.sum())})",
                marker=dict(size=2.5, color=COLOUR_MATCH_OUTSIDE), hoverinfo="skip",
                visible="legendonly"))
        if traces:
            body.append(page.figure(_style_3d(
                go.Figure(traces),
                "Map matching links on the final camera trajectory "
                "(click the map entries to show it)")))
        body.append(page.figure(bar))
    except Exception as e:
        body.append(f"<p class='error'>Map matching plots failed: {html.escape(str(e))}</p>")
    page.section("map_matching", "Map matching", "".join(body))


def summary_section(page: Page, evaluations: List[PrefixEvaluation]):
    """One row per log prefix: the headline numbers, to compare at a glance."""
    rows = []
    for e in evaluations:
        vo = e.results.get("vo", {})
        objects = [r for r in object_rows(e.results) if r["ground_truth"]]
        rme_t = [r["rme_t"] for r in objects if r["rme_t"] is not None]
        rme_r = [r["rme_r"] for r in objects if r["rme_r"] is not None]
        rows.append([
            e.prefix,
            _stat(vo.get("ape_translation"), "rmse"), _stat(vo.get("ape_rotation"), "rmse"),
            _stat(vo.get("rpe_translation"), "rmse"), _stat(vo.get("rpe_rotation"), "rmse"),
            len(objects),
            float(np.mean(rme_t)) if rme_t else None, float(np.mean(rme_r)) if rme_r else None,
            "failed" if e.error else "ok"])
    body = ("<p class='note'>Camera: rmse over frames. Objects: RME averaged over objects "
            "(each object's mean over its frames). Details per prefix below.</p>"
            + html_table(["prefix", "cam APE t [m]", "cam APE r [deg]", "cam RPE t [m]",
                          "cam RPE r [deg]", "# objects", "RME t [m]", "RME r [deg]", "status"], rows))
    page.section("summary", "Summary", body)


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def make_report(results_folder: str) -> str:
    results_folder = os.path.abspath(results_folder)
    prefixes = sorted(search_for_results_prefixes(results_folder))
    log.info(f"Found log prefixes {prefixes} in {results_folder}")

    evaluations = [evaluate_prefix(results_folder, p) for p in prefixes]

    # Machine-readable metrics: same result dicts as DatasetEvaluator
    metrics = {e.prefix: (_to_jsonable(e.results) if not e.error
                          else {"error": e.error, **_to_jsonable(e.results)})
               for e in evaluations}
    with open(os.path.join(results_folder, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    page = Page()
    summary_section(page, evaluations)
    for evaluation in evaluations:
        prefix_section(page, evaluation)
    map_matching_section(page, results_folder, evaluations)

    # Timing
    samples_csv = os.path.join(results_folder, "statistics_samples.csv")
    summary_csv = os.path.join(results_folder, "statistics_summary.csv")
    if os.path.isfile(samples_csv):
        body = ["<p class='note'>From statistics_samples.csv. Only the last 1000 samples "
                "per timer are kept by the system.</p>"]
        try:
            body += [page.figure(f) for f in timing_figures(samples_csv)]
        except Exception as e:
            body.append(f"<p class='error'>Timing plots failed: {html.escape(str(e))}</p>")
        if os.path.isfile(summary_csv):
            summary = pd.read_csv(summary_csv)
            body.append("<h3>Summary (whole run)</h3>")
            body.append(html_table(list(summary.columns),
                                   summary.astype(object).where(summary.notna(), None).values.tolist()))
        page.section("timing", "Timing", "".join(body))

    # Run provenance, if recorded
    run_info = os.path.join(results_folder, "run_info.txt")
    if os.path.isfile(run_info):
        with open(run_info) as f:
            page.section("run", "Run info", f"<pre>{html.escape(f.read())}</pre>")

    report_path = os.path.join(results_folder, "report.html")
    with open(report_path, "w") as f:
        f.write(page.render(f"DynoSAM report: {os.path.basename(results_folder)}", results_folder))
    log.info(f"Wrote {report_path} and metrics.json")
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_folder", help="Folder containing the *_log.csv files of one run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(make_report(args.results_folder))


if __name__ == "__main__":
    main()
