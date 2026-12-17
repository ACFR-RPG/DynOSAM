# DynoSAM 2

> Draft, unpolished: will replace the main README for DynoSAM 2.

## Output Topics

Topics are published relative to the node's namespace; check the full names
with `ros2 topic list`. Poses are published in the robot convention (z up,
x forward) in the `odom` frame.

### Camera trajectory (RViz)

| Topic | Type | What is drawn |
|---|---|---|
| `odometry` | `nav_msgs/Odometry` | Current camera pose and velocity. |
| `odometry_path` | `nav_msgs/Path` | The whole camera trajectory, updated when the full graph corrects it. |
| `keyframes` | `visualization_msgs/MarkerArray` | Camera frustums: **bluish green** (larger) = current frame; **vermillion** = the last 10 camera keyframes. |
| `map_matches` | `visualization_msgs/MarkerArray` | Lines from each keyframe where VIO map matching re-found landmarks to the keyframe each re-found landmark was first seen in (among the keyframes matching searched). **Yellow, opaque** = linked keyframe was outside the VIO window when the match happened (a long-range re-find). **Sky blue, faint** = linked keyframe was still in the VIO window. Each keyframe's lines are shown for 5 s, then disappear. Only with `--enable_vio_matching=true`. |
| `trajectory_corrections` | `visualization_msgs/MarkerArray` | **Currently disabled** (advertised, nothing published). The camera trajectory coloured by how far each frame moved at the **last full-graph sync**: **light tint of vermillion** = not moved, through to full **vermillion** = moved 10 cm or more. Replaced at every sync, so a large correction (e.g. after a long-range map match) stands out. Frames newer than the last sync show as not moved. Only with `--use_fullgraph=true`. |
| `map` | `sensor_msgs/PointCloud2` | Landmarks: static in **black**, object landmarks (currently tracked objects only) in the object's colour. |

### Objects (RViz)

| Topic | Type | What is drawn |
|---|---|---|
| `object_odometry` | `ObjectOdometry` | Current object poses/motions. |
| `object_odometry_path` | `MultiObjectOdometryPath` | Each object's trajectory, in a colour unique to the object id. |
| `object_keyframes` | `visualization_msgs/MarkerArray` | Object keyframes (last 10) in the object's colour: darker = anchor keyframe, lighter = regular keyframe. |

### Tracking image (`visual_tracks`)

| Drawn | Meaning |
|---|---|
| **Blue dot** | Static feature that is a landmark in the VIO map. |
| **Red circle + red arrow** | Static feature tracked by optical flow but not (yet) a landmark; the arrow goes from its position in the reference frame. |
| **Coloured dots / circles + arrows** (object colour) | Object features: bright filled dot = object landmark, darker circle + arrow = tracked only. |
| Text line | Frame id, number of VO tracks, camera keyframe count, tracking quality; on keyframes where matching ran: `[map matches: N (older KFs: M)]` (M = re-found landmarks linked to keyframes outside the window; `N = 0` means matching ran and found nothing). |

### Ground truth (when available)

Published under the ground-truth node: `odometry`, `odometry_path`,
`object_odometry_path`.
