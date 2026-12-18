# Object tracking work in progress (branch dynosam2-claude-object-tracking)

Notes to resume the discussion, last updated 2026-12-18. The numbers come from the runs in
`results/claude_runs/` on the desktop; they are not in the repo.

## What exists

**Trackers** (`--object_tracker=`):
- `byte`: ByteTrack baseline.
- `byte3d`: ByteTrack with boxes predicted from the estimated 3D object state (`--byte3d_box_predictor=motion_shift`, `--byte3d_keep_lost_with_prior`).
- `factor_graph`: closed-loop discrete factor-graph association (`dynosam_nn/trackers/FactorGraphAssociation`, `FactorGraphObjectTracker`):
  - association variables `a_d ∈ {object, NEW, CLUTTER}` and existence variables `e_j`, solved by MAP plus marginals;
  - Student-t (ν = 4) box likelihood, with σ calibrated on a replay dump and growing with the prediction horizon;
  - a 2D Kalman stand-in for objects that have no 3D state;
  - optional median mask depth (`--fg_tracker_use_depth`);
  - an IPDA-style existence filter (`p_s` 0.98, confirm 0.8, delete 0.05);
  - predicted boxes clipped to the image;
  - tests in `dynosam_nn/test/test_factor_graph_tracker.cc`.
- `factor_graph_dynamics`: `dynosam2/frontend/DynamicsObjectTracker` adds a 3D "dynamics" log-likelihood to each (detection d, track j) pair:
  - **Features:** at j's matched detection at `t_e` (its last estimate), corners are found in the mask, given 3D points from the depth image, and tracked by KLT into image k.
  - **Pose:** the features inside d's mask go through P3P RANSAC exactly as the frontend's object odometry does (Kneip, 2 px, 100 iterations, accepted if > 10 inliers and inlier ratio > 0.6). This gives `L_W_k` under the hypothesis "d is j". It is then refined with the reprojections plus d's box through the motion-shift box.
  - **Score:** the implied twist from j's last pose is compared with j's estimated twist. Only the linear velocity is scored (`use_angular=false`), at the owner's request.
  - `FlowRefinement` is not reproduced.

The 2D motion-shift box error stays as it is. The dynamics term is an extra constraint, so the motion model is counted twice; the owner accepted that.

**Evaluation** (`tracker_eval.py`, `tracker_eval_summary.py` in this folder):
- Ground-truth ids come from Vicon helmets projected into the image, with Hungarian matching.
- A match is **ambiguous** (not judged) when a helmet falls in more than one head region, or a box contains two helmets.
- The **consistency metrics** follow the owner's point that a wrong id is fine if it stays:
  - switches (within 5 images);
  - temporary swaps (the person comes back within 30 images);
  - transfers (a track changes person);
  - new id after a gap;
  - consistent run lengths.
- IDF1 is secondary.
- `mpt_5p_5` is used for fitting and `mpt_5p_2` is held out; 3 repeats each.

## Results so far (mean of 3 runs)

**`mpt_5p_2` (held out):**

| Tracker | Switches | Transfers | Mean consistent run | IDF1 |
|---|---|---|---|---|
| byte3d + motion_shift + history | 22.0 ± 2.2 | 3.7 | 29.8 | 0.19 |
| FG without depth | 18.0 ± 2.2 | 2.7 | 32.7 | 0.21 |
| FG with depth | 17.7 ± 0.9 | 4.3 | 32.8 | 0.21 |

**`mpt_5p_5`:** all three trackers have about 31 switches.

FG gives slightly fewer switches on the held-out sequence; depth adds nothing. FG versus FG+dynamics has not been evaluated yet.

## Key finding (2026-12-18): object velocities are not smooth

The owner saw predicted boxes drift and an id switch (`mpt_5p_5`, frame 9, track 3 → 5).

**Transforms checked and fine:**
- the PnP pose minus the estimate is unbiased (about 1 cm mean, robust spread 3–6 cm);
- the predicted camera is 0.4 cm off;
- the frontend's `G → H → L` composition gives the same result as `T_Cte_L`.

**Cause:** the prior's body velocity (`DoGraph::getBodyVelocity`) is a finite difference of the last **two** BA poses `L_W`, and it jitters badly. Track 3's yaw rate went −1.47 → +3.51 → 0.75 rad/s over frames 8–10. Velocity is **not** a variable of the object BA. The only smoothing is the `HybridSmoothingFactor` on the newest three motions, with loose σ's (0.2 rad, 0.1 m).

Prediction error against the next estimate by horizon:

| Horizon | n | Median error |
|---|---|---|
| 1 frame | 965 | 1.7 cm |
| 2 frames | 25 | 12.5 cm |
| 3 frames | 5 | 24 cm |
| 5 frames | 3 | 66 cm |

Other measurements:
- **PnP against the estimate:** about 8 cm and 3.5° median.
- **One-frame linear-velocity residual:** median 1.18 m/s for the correct track against 1.78 for others, a weak separation because 8 cm of PnP noise over one frame is already about 1.2 m/s.
- **j's map points inside j's own mask:** only a median of 52%.

**Owner's decision: the estimator MUST provide smoothed object velocities. This is vital and has complexities** (anchor segments redefine `L`, the BA is windowed, full-graph sync, real-time budget). Options:
- tighten the smoothing factor;
- add a velocity state with a constant-velocity factor to the object BA (the proper fix).

**Current stand-in, for TESTING ONLY:** `getBodyVelocity(frame, v, span)` differences over up to `span` states in the same anchor segment. The tracking prior uses `--object_prior_velocity_span=5`; all other callers keep span 1. The owner does not want this design; the estimates themselves should hold smoothed velocities.

## Summary of the discussions (up to 2026-12-18)

**Closed-loop association:** the owner chose option (b), a factor-graph association in place of ByteTrack's cascade. Decisions:
- Kalman stand-in boxes for objects without a 3D state;
- optional depth image;
- IPDA-style existence;
- predicted boxes clipped to the image.

**Fair evaluation:** depth gives FG extra information, so the ablation is byte3d + motion_shift + history, FG without depth, and FG with depth.
- Vicon helmets give the ground-truth ids.
- `mpt_5p_2` is held out.

**Evaluation metric:** the owner wants id *consistency*, not agreement with the ground-truth id. A wrong id that is then kept for the rest of the trajectory is good. So the evaluation counts switches, swaps and transfers; ambiguous ground truth (merged boxes) is not judged.

**3D dynamics term, the owner's idea:** the association `a_d = j` determines the pose and velocity, so a detection should only become object j if its 3D pose and velocity are consistent with j's history. Settled:
- keep the 2D motion-shift box error as it stands, and add the dynamics as a second constraint; counting the motion model twice is acceptable;
- do not turn the 2D detection into a point, and the detection must still be used;
- (b): j's pose under "d is j" comes from j's tracked points inside d's mask, via PnP;
- (ii): refine that pose with d's box through the motion-shift box;
- implement it inside dynosam2 as `DynamicsObjectTracker`;
- compute the PnP exactly like the frontend, which is done;
- the `T_Cte_L` composition is equivalent to the frontend's `G → H → L`, so it was kept;
- score only position and linear velocity, not angular.

**Bug hunt** (the owner saw predictions deviate quickly and an id switch at frame 9): the transforms are fine. The cause is a jittery two-pose finite-difference velocity, because the BA holds no velocity and the smoothing factor is weak.

**Owner's decision:** the estimator must provide smoothed velocities. This is vital and needs dedicated design time. The span stand-in is for testing only.

## Next steps

1. Run `trk_dbg_dyn_mpt_5p_5` with the span stand-in and check:
   - frame 9;
   - prediction error against horizon;
   - the linear-velocity residual for the correct track against other tracks.

   Then refit `DynamicsParams::sigma_twist[3..5]` on `mpt_5p_5`.
2. Evaluate FG against FG+dynamics without depth: 3 repeats on both sequences, scored with `tracker_eval.py`.
3. Design smoothed object velocities in the estimator: a design discussion first, Tier 1.
4. Open items:
   - `test_concepts.cc` replay still duplicates the association model;
   - the full `dynosam2` / `dynosam_nn` test suites have not been re-run;
   - outlier rejection / rigidity (map points outside the mask);
   - the 3D-quadric box idea.

## Run commands used

These use the run-dynosam2 skill; dataset provider 8 is USYD-4D:

```
.claude/skills/run-dynosam2/run.sh dataset NAME /root/data/usyd_4d/processed/mpt_5p_5 8 -- \
  --log_trajectories=true --object_tracker=factor_graph_dynamics \
  --byte3d_box_predictor=motion_shift --fg_tracker_use_depth=false --tracker_debug_output=true
python3 docs/object_tracking/tracker_eval.py /root/data/usyd_4d/processed/mpt_5p_2 RUN_DIRS... --json out.json --timeline
```
