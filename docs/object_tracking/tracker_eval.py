#!/usr/bin/env python3
"""Identity evaluation of object trackers on USYD-4D with Vicon helmets.

Ground-truth identity per tracked box: each Vicon helmet (object_ids.csv
category 'helmet') is projected into the image with the Vicon camera pose
(camera_pose.csv, optical frame) and intrinsics (calibration.yaml). A tracked
box can take a helmet whose projection lies in its head region (horizontally
within the box widened by 10% each side, vertically from 15% of the height
above its top to 35% of the height below it); helmets and boxes are matched
one-to-one per image (Hungarian, cost = distance to the box's head point at 8%
of its height, normalised by box height).

Ground-truth detections: helmets projected inside the image (in front of the
camera). Occluded helmets are counted too, so recall-like measures are lower
bounds shared by all trackers.

Measures (per run) are about identity consistency, not about which id a
person has (a wrong id kept for the rest of the run is fine):
- switches: a person's track differs from the track at its previous match
  within SHORT_GAP images; temporary_swaps: of those, the person returns to
  the previous track within RETURN_WINDOW images;
- transfers: a track's person differs from its person at the track's previous
  match within SHORT_GAP images (one track jumping between people);
- new_id_after_gap: a new track after the person was out of view / untracked
  for more than SHORT_GAP images (no re-identification; not a switch);
- mean_consistent_run: mean length of uninterrupted person-track runs;
  matches_in_runs_ge_30: fraction of matches in runs of >= 30 images.
IDF1 (Ristani et al. 2016) is reported as a secondary, GT-agreement measure.

Usage: tracker_eval.py DATASET_DIR RUN_DIR [RUN_DIR ...] [--json OUT]
       tracker_eval.py DATASET_DIR --draw RUN_DIR FRAME OUT.png
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation


#: an ID switch within this many images of the person's previous match counts
#: as a switch while tracked (else: a new id after a gap, e.g. re-entering view)
SHORT_GAP = 5
#: a switch whose person goes back to its previous track within this many
#: images is a temporary swap
RETURN_WINDOW = 30


def load_dataset(dataset):
    calib = yaml.safe_load(open(os.path.join(dataset, 'calibration.yaml')))
    K = np.array(calib['camera']['camera_matrix'])
    size = (calib['camera']['image_width'], calib['camera']['image_height'])
    helmets = {int(r['object_id']) for r in csv.DictReader(
        open(os.path.join(dataset, 'object_ids.csv'))) if r['category'] == 'helmet'}

    def pose(r):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(
            [float(r[k]) for k in ('qx', 'qy', 'qz', 'qw')]).as_matrix()
        T[:3, 3] = [float(r[k]) for k in ('tx', 'ty', 'tz')]
        return T
    cameras = {int(r['stamp']): pose(r) for r in csv.DictReader(
        open(os.path.join(dataset, 'camera_pose.csv')))}
    objects = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(dataset, 'object_pose.csv'))):
        if int(r['object_id']) in helmets:
            objects[int(r['stamp'])][int(r['object_id'])] = pose(r)[:3, 3]
    return K, size, cameras, objects


def project_helmets(K, size, T_W_C, helmets):
    """Pixel of each helmet in front of the camera and inside the image."""
    out = {}
    T_C_W = np.linalg.inv(T_W_C)
    for gid, p_W in helmets.items():
        p_C = T_C_W[:3, :3] @ p_W + T_C_W[:3, 3]
        if p_C[2] < 0.3:
            continue
        u, v = (K @ (p_C / p_C[2]))[:2]
        if 0 <= u < size[0] and 0 <= v < size[1]:
            out[gid] = (u, v)
    return out


def assign(pixels, boxes):
    """One-to-one helmet -> box index for helmets in a box's head region."""
    gids = list(pixels)
    if not gids or not boxes:
        return {}
    cost = np.full((len(gids), len(boxes)), 1e6)
    for i, g in enumerate(gids):
        u, v = pixels[g]
        for j, (x, y, w, h) in enumerate(boxes):
            if x - 0.1 * w <= u <= x + 1.1 * w and y - 0.15 * h <= v <= y + 0.35 * h:
                cost[i, j] = np.hypot(u - (x + w / 2), v - (y + 0.08 * h)) / h
    rows, cols = linear_sum_assignment(cost)
    return {gids[r]: c for r, c in zip(rows, cols) if cost[r, c] < 1e6}


def load_tracked(run):
    frames = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(run, 'tracker_debug', 'tracked.csv'))):
        frames[int(r['timestamp_ns'])].append(
            (int(r['track_id']), tuple(float(r[k]) for k in 'xywh')))
    return frames


def evaluate(dataset_data, run):
    frames = identity_sequences(dataset_data, run)
    status, transfer, switches, transfers, returns, segments = \
        consistency_events(frames)
    gt_count = sum(len(f[1]) for f in frames)
    pred_count = sum(len(f[2]) for f in frames)
    pairs = [(i, g, t) for i, f in enumerate(frames) for g, t in f[1].items()
             if t is not None and t != AMBIGUOUS]
    ambiguous = sum(t == AMBIGUOUS for f in frames for t in f[1].values())
    matched_pred = len(pairs)

    # IDF1 (agreement with GT identity, secondary)
    gts = sorted({g for _, g, _ in pairs})
    tids = sorted({t for _, _, t in pairs})
    counts = np.zeros((len(gts), len(tids)))
    for _, g, t in pairs:
        counts[gts.index(g), tids.index(t)] += 1
    idtp = counts[linear_sum_assignment(-counts)].sum() if pairs else 0.0
    new_after_gap = sum(v == 'new_after_gap' for st in status for v in st.values())
    seg = np.array(segments) if segments else np.zeros(1)
    return {
        'switches': len(switches),
        'temporary_swaps': returns,
        'transfers': len(transfers),
        'new_id_after_gap': new_after_gap,
        'switches_per_100_matches': 100.0 * len(switches) / max(matched_pred, 1),
        'mean_consistent_run': float(seg.mean()),
        'matches_in_runs_ge_30': float(seg[seg >= 30].sum() / max(seg.sum(), 1)),
        'matched_fraction': matched_pred / max(gt_count, 1),
        'ambiguous_fraction': ambiguous / max(gt_count, 1),
        'unmatched_tracked': pred_count - matched_pred - ambiguous,
        'IDF1': 2 * idtp / max(gt_count + pred_count, 1),
        'track_ids_total': len({t for f in frames for t, _ in f[2]}),
    }


#: track id given to a person whose match is ambiguous (see identity_sequences)
AMBIGUOUS = -1


def in_head_region(pixel, box):
    u, v = pixel
    x, y, w, h = box
    return x - 0.1 * w <= u <= x + 1.1 * w and y - 0.15 * h <= v <= y + 0.35 * h


def identity_sequences(dataset_data, run):
    """Per image index: {gt id: track id, None (no box) or AMBIGUOUS} for
    helmets in view, plus the tracked boxes and helmet pixels.

    A match is ambiguous when the person's helmet is in the head region of
    more than one box, or the box it is matched to has another helmet in its
    head region (e.g. the detector merged two people): identity is not judged
    there."""
    K, size, cameras, objects = dataset_data
    tracked = load_tracked(run)
    frames = []
    for stamp in sorted(cameras):
        pixels = project_helmets(K, size, cameras[stamp], objects.get(stamp, {}))
        dets = tracked.get(stamp, [])
        matches = assign(pixels, [b for _, b in dets])
        ids = {}
        for g in pixels:
            if g not in matches:
                ids[g] = None
                continue
            box = dets[matches[g]][1]
            in_boxes = sum(in_head_region(pixels[g], b) for _, b in dets)
            shared = any(h != g and in_head_region(pixels[h], box) for h in pixels)
            ids[g] = AMBIGUOUS if in_boxes > 1 or shared else dets[matches[g]][0]
        frames.append((stamp, ids, dets, pixels, matches))
    return frames


def consistency_events(frames):
    """Identity-consistency events, independent of which track id a person
    started with (a wrong id kept for the rest of the run is consistent).

    Per image index and person: 'ok' (same track as the person's previous
    match), 'switch' (person now held by a different track than at its
    previous match, within SHORT_GAP images), 'new_after_gap' (different track
    after a longer gap), 'first' or None (no box). Also per image and person:
    whether the track was transferred, i.e. it held a different person at its
    own previous match (within SHORT_GAP images).
    Returns (status, transfer, switch_events, transfer_events, returns,
    segments) where returns counts switches whose person goes back to the
    previous track within RETURN_WINDOW images (a temporary swap) and
    segments are the lengths (in images) of consistent person-track runs.
    """
    status = [dict() for _ in frames]
    transfer = [dict() for _ in frames]
    person_last, track_last = {}, {}
    switch_events, transfer_events = [], []
    segments, current = [], {}
    for i, (_, ids, _, _, _) in enumerate(frames):
        for g, t in ids.items():
            if t is None:
                status[i][g] = None
                continue
            if t == AMBIGUOUS:
                # not judged; the person is still observed (no gap)
                status[i][g] = 'ambiguous'
                if g in person_last:
                    person_last[g] = (person_last[g][0], i)
                continue
            # person side: did the person change track?
            if g not in person_last:
                status[i][g] = 'first'
            elif person_last[g][0] == t:
                status[i][g] = 'ok'
            elif i - person_last[g][1] <= SHORT_GAP:
                status[i][g] = 'switch'
                switch_events.append((i, g, person_last[g][0], t))
            else:
                status[i][g] = 'new_after_gap'
            # track side: did the track change person?
            if t in track_last and track_last[t][0] != g and \
                    i - track_last[t][1] <= SHORT_GAP:
                transfer[i][g] = track_last[t][0]
                transfer_events.append((i, t, track_last[t][0], g))
            # consistent segment of this person with this track
            if g in current and current[g][0] == t:
                current[g][2] = i
            else:
                if g in current:
                    segments.append(current[g][2] - current[g][1] + 1)
                current[g] = [t, i, i]
            person_last[g] = (t, i)
            track_last[t] = (g, i)
    segments += [c[2] - c[1] + 1 for c in current.values()]

    # temporary swaps: the person returns to its previous track soon after
    returns = 0
    for i, g, old, _ in switch_events:
        for j in range(i + 1, min(i + 1 + RETURN_WINDOW, len(frames))):
            if frames[j][1].get(g) == old:
                returns += 1
                break
    return status, transfer, switch_events, transfer_events, returns, segments


def majority_track(frames):
    """Each GT person's most frequent track id (their 'own' id)."""
    counts = defaultdict(lambda: defaultdict(int))
    for _, ids, _, _, _ in frames:
        for g, t in ids.items():
            if t is not None:
                counts[g][t] += 1
    return {g: max(c, key=c.get) for g, c in counts.items()}


def timeline(dataset_data, runs, out):
    """One panel per run: a row per GT person, coloured by the track id that
    holds them in each image (grey: in view, no box; white: out of view)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    palette = plt.get_cmap('tab20').colors
    fig, axes = plt.subplots(len(runs), 1, figsize=(14, 1.2 + 1.6 * len(runs)),
                             sharex=True, squeeze=False)
    for ax, run in zip(axes[:, 0], runs):
        frames = identity_sequences(dataset_data, run)
        gts = sorted({g for _, ids, _, _, _ in frames for g in ids})
        m = evaluate(dataset_data, run)
        status, transfer, _, _, _, _ = consistency_events(frames)
        for row, g in enumerate(gts):
            segments = []  # [track id or None, start, end]
            for i, (_, ids, _, _, _) in enumerate(frames):
                if g not in ids:
                    continue
                t = ids[g]
                if segments and segments[-1][0] == t and segments[-1][2] == i:
                    segments[-1][2] = i + 1
                else:
                    segments.append([t, i, i + 1])
                if status[i].get(g) == 'switch':
                    ax.plot([i, i], [row + 0.86, row + 1.0], color='red', lw=1.6)
                if g in transfer[i]:
                    ax.plot([i, i], [row, row + 0.14], color='darkorange', lw=1.6)
            for t, a, b in segments:
                colour = ((0.85, 0.85, 0.85) if t is None else
                          (0.55, 0.45, 0.7) if t == AMBIGUOUS else palette[t % 20])
                height = 0.3 if t == AMBIGUOUS else 0.7
                ax.add_patch(plt.Rectangle((a, row + 0.5 - height / 2), b - a, height,
                                           color=colour, lw=0))
                if t is not None and t != AMBIGUOUS and b - a >= 12:
                    ax.text((a + b) / 2, row + 0.5, str(t), ha='center', va='center',
                            fontsize=6.5, color='black')
        ax.set_yticks([r + 0.5 for r in range(len(gts))])
        ax.set_yticklabels([f'person {g}' for g in gts], fontsize=8)
        ax.set_ylim(0, len(gts))
        ax.set_xlim(0, len(frames))
        ax.set_title(f'{os.path.basename(run.rstrip("/"))}:  switches {m["switches"]} '
                     f'({m["temporary_swaps"]} temporary swaps),  track transfers {m["transfers"]},  '
                     f'mean consistent run {m["mean_consistent_run"]:.1f} images,  '
                     f'new id after gap {m["new_id_after_gap"]}', fontsize=9, loc='left')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[-1, 0].set_xlabel('image index')
    fig.legend(handles=[Patch(color=(0.85, 0.85, 0.85), label='in view, no tracked box'),
                        Patch(color=(0.55, 0.45, 0.7), label='ambiguous (not judged)'),
                        Patch(color='white', label='out of view'),
                        plt.Line2D([], [], color='red', lw=2,
                                   label='ID switch: person now held by another track (top)'),
                        plt.Line2D([], [], color='darkorange', lw=2,
                                   label='track transfer: this track held another person (bottom)')],
               loc='upper right', fontsize=8, frameon=False, ncol=5)
    fig.text(0.01, 0.005, 'Bars: track id holding the person (number = track id; colours '
             'repeat every 20 ids). A new id after the person was out of view / untracked '
             f'> {SHORT_GAP} images is not a switch.', fontsize=8, va='bottom')
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out, dpi=110)


def panel(dataset, frames, events, index, title):
    """One run's image: tracked boxes in their track colour with id; helmets
    as dots labelled P<person>-><track>: green = same track as the person's
    previous match (or first), red = ID switch within the last HOLD images
    (label shows the previous track), orange = the track was taken from
    another person, grey = no box."""
    import cv2
    import matplotlib
    HOLD = 8
    status, transfer, switches, _, _, _ = events
    stamp, ids, dets, pixels, matches = frames[index]
    image = cv2.imread(os.path.join(dataset, 'rgb', f'{stamp}.png'))
    for t, (x, y, w, h) in dets:
        c = tuple(int(255 * v) for v in reversed(matplotlib.cm.tab20.colors[t % 20]))
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), c, 2)
        cv2.putText(image, f'trk {t}', (int(x) + 2, int(y + h) - 4), 0, 0.45, c, 1)
    recent = {g: old for i, g, old, _ in switches if index - HOLD < i <= index}
    for g, (u, v) in pixels.items():
        t = ids[g]
        label = f'P{g}' + ('' if t is None else f'->{t}')
        if t is None:
            colour = (150, 150, 150)
        elif t == AMBIGUOUS:
            colour = (200, 120, 160)
            label = f'P{g} ambiguous'
        elif g in transfer[index]:
            colour = (0, 140, 255)
            label += f' (trk from P{transfer[index][g]})'
        elif g in recent:
            colour = (0, 0, 255)
            label += f' (was {recent[g]})'
        else:
            colour = (0, 200, 0)
        cv2.circle(image, (int(u), int(v)), 5, colour, -1)
        cv2.putText(image, label, (int(u) + 7, int(v) + 4), 0, 0.5, colour, 2)
    cv2.rectangle(image, (0, 0), (image.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(image, title, (5, 16), 0, 0.5, (255, 255, 255), 1)
    return image


def frames_side_by_side(dataset, dataset_data, runs, out_dir, video=None):
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    seqs = [identity_sequences(dataset_data, r) for r in runs]
    events = [consistency_events(s) for s in seqs]
    names = [os.path.basename(r.rstrip('/')) for r in runs]
    writer = None
    for i in range(len(seqs[0])):
        row = np.hstack([panel(dataset, s, e, i, f'{n}  image {i}')
                         for s, e, n in zip(seqs, events, names)])
        cv2.imwrite(os.path.join(out_dir, f'frame_{i:06d}.png'), row)
        if video:
            if writer is None:
                writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*'mp4v'), 10,
                                         (row.shape[1], row.shape[0]))
            writer.write(row)
    if writer:
        writer.release()


def draw(dataset, dataset_data, run, frame, out):
    import cv2
    K, size, cameras, objects = dataset_data
    stamps = sorted(cameras)
    stamp = stamps[frame]
    image = cv2.imread(os.path.join(dataset, 'rgb', f'{stamp}.png'))
    pixels = project_helmets(K, size, cameras[stamp], objects.get(stamp, {}))
    dets = load_tracked(run).get(stamp, [])
    for t, (x, y, w, h) in dets:
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), (255, 255, 255), 1)
        cv2.putText(image, f'trk {t}', (int(x), int(y) - 3), 0, 0.4, (255, 255, 255), 1)
    matches = assign(pixels, [b for _, b in dets])
    for g, (u, v) in pixels.items():
        colour = (0, 255, 0) if g in matches else (0, 0, 255)
        cv2.circle(image, (int(u), int(v)), 5, colour, -1)
        cv2.putText(image, f'GT {g}', (int(u) + 6, int(v)), 0, 0.45, colour, 1)
    cv2.imwrite(out, image)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('runs', nargs='*')
    ap.add_argument('--draw', nargs=3, metavar=('RUN', 'FRAME', 'OUT'))
    ap.add_argument('--json')
    ap.add_argument('--timeline', help='write the per-person timeline of RUNS')
    ap.add_argument('--frames', help='write side-by-side images of RUNS here')
    ap.add_argument('--video', help='with --frames: also an mp4')
    args = ap.parse_args()
    data = load_dataset(args.dataset)
    if args.draw:
        draw(args.dataset, data, args.draw[0], int(args.draw[1]), args.draw[2])
    results = {}
    for run in args.runs:
        results[os.path.basename(run.rstrip('/'))] = m = evaluate(data, run)
        print(os.path.basename(run.rstrip('/')),
              ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in m.items()))
    if args.timeline:
        timeline(data, args.runs, args.timeline)
    if args.frames:
        frames_side_by_side(args.dataset, data, args.runs, args.frames, args.video)
    if args.json:
        json.dump(results, open(args.json, 'w'), indent=1)
