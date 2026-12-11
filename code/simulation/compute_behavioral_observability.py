#!/usr/bin/env python3
"""Descriptive motion-conditioned temporal observability of distance/CPA-selected pairs.

Analysis design fixed before examining visibility outcomes: retrospectively align
canonical vehicle-involved unordered pairs to their earliest observed minimum
center separation within the analysis interval (frames 6001--8000 by default;
``--frame-lo``/``--frame-hi`` select another interval such as the full record). Evaluate strictly pre-anchor samples
in complete 1, 2 (primary), and 3 s windows, requiring the anchor sample as well.
These are measured-trajectory visibility descriptions, not behavioral responses,
collision deadlines, independent encounters, or environmental outcomes.

Raw identifiers and per-perspective/frame records are written only to the
explicit private-output directory outside the repository. Public outputs contain
aggregate statistics, code/input hashes, design, and validation only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
import sys

import numpy as np
import pandas as pd

from parametric_ego_sweep import SensorConfig, compute_ego_occlusion

VEHICLES = frozenset({'car', 'truck'})
CLASSES = frozenset({'car', 'truck', 'pedestrian', 'bicycle'})
DT = 0.1
FOVS = (120, 360)
HORIZONS = (1, 2, 3)
DEFAULT_LO, DEFAULT_HI = 6001, 8000
REPO = Path(__file__).resolve().parents[2]
NUMERIC = ['bbox_center_x', 'bbox_center_y', 'bbox_dx', 'bbox_dy', 'bbox_yaw']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def normalized(series):
    return series.str.lower().replace({'bike': 'bicycle'})


def complete_window(shared, anchor, horizon):
    """Require N+1 poses; visibility uses N samples excluding the anchor."""
    n = int(round(horizon / DT))
    return all(f in shared for f in range(anchor - n, anchor + 1))


def kinematics(positions, horizon):
    """Nonoverlapping 0.5 s chords reduce frame-level centroid jitter."""
    xy = np.asarray(positions, dtype=float)
    n = int(round(horizon / DT))
    if xy.shape != (n + 1, 2) or n % 5:
        raise ValueError('kinematics requires a complete window divisible by 0.5 s')
    chords = np.linalg.norm(np.diff(xy[::5], axis=0), axis=1)
    first = float(np.linalg.norm(xy[5] - xy[0]) / 0.5)
    final = float(np.linalg.norm(xy[-1] - xy[-6]) / 0.5)
    return {
        'estimated_mean_speed_mps': float(chords.sum() / horizon),
        'one_second_chord_speed_mps': float(np.linalg.norm(np.diff(xy[::10], axis=0), axis=1).sum() / horizon),
        'initial_half_second_speed_mps': first,
        'final_half_second_speed_mps': final,
        'speed_change_mps': final - first,
        'net_displacement_speed_mps': float(np.linalg.norm(xy[-1] - xy[0]) / horizon),
        'tenth_second_chord_speed_mps': float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() / horizon),
    }


def speed_bin(value):
    return '<2 m/s' if value < 2 else ('2–<5 m/s' if value < 5 else '≥5 m/s')


def visibility_metrics(visible, horizon):
    a = np.asarray(visible, dtype=bool)
    assert len(a) == int(round(horizon / DT))
    longest = run = 0
    for v in a:
        run = 0 if v else run + 1
        longest = max(longest, run)
    fraction = float(a.mean())
    return {'visible_fraction': fraction,
            'unavailable_time_s': float(horizon * (1 - fraction)),
            'longest_unavailable_run_s': longest * DT,
            'all_visible': bool(a.all()), 'never_visible': bool((~a).all())}


def partner_status(frame, ego_tid, partner_tid, sensor):
    ego = frame.loc[frame.track_id == ego_tid]
    if len(ego) != 1:
        raise ValueError('ego missing or duplicate')
    ego = ego.iloc[0]
    scene = frame.loc[frame.track_id != ego_tid]
    assert ego_tid not in scene.track_id.values
    status = compute_ego_occlusion(float(ego.bbox_center_x), float(ego.bbox_center_y),
                                   float(ego.bbox_yaw), scene, sensor, VEHICLES)
    if partner_tid not in status:
        raise ValueError('partner missing')
    return status[partner_tid]


def reference_status(frame, ego_tid, partner_tid, sensor):
    """Independent scalar bin-set construction for sampled validation only.

    Uses no canonical corner/angle/occlusion helpers. Computes the target's
    blocking range from the covered-bin sets of preceding vehicle objects.
    """
    ego = frame.loc[frame.track_id == ego_tid].iloc[0]
    heading = float(ego.bbox_yaw)
    sx = float(ego.bbox_center_x) + sensor.offset_x * math.cos(heading) - sensor.offset_y * math.sin(heading)
    sy = float(ego.bbox_center_y) + sensor.offset_x * math.sin(heading) + sensor.offset_y * math.cos(heading)
    half = math.radians(sensor.fov_deg) / 2
    n = sensor.theta_bins
    width = 2 * math.pi / n
    objects = []
    for row in frame.loc[frame.track_id != ego_tid].itertuples(index=False):
        x, y = float(row.bbox_center_x), float(row.bbox_center_y)
        distance = math.hypot(x - sx, y - sy)
        rel = (math.atan2(y - sy, x - sx) - heading + math.pi) % (2 * math.pi) - math.pi
        covered = set()
        corners_dist = []
        valid = []
        corner_angles = []
        for sign_x, sign_y in [(1, 1), (1, -1), (-1, -1), (-1, 1)]:
            lx, ly = sign_x * row.bbox_dx / 2, sign_y * row.bbox_dy / 2
            cx = x + lx * math.cos(row.bbox_yaw) - ly * math.sin(row.bbox_yaw)
            cy = y + lx * math.sin(row.bbox_yaw) + ly * math.cos(row.bbox_yaw)
            angle = (math.atan2(cy - sy, cx - sx) - heading + math.pi) % (2 * math.pi) - math.pi
            corners_dist.append(math.hypot(cx - sx, cy - sy))
            corner_angles.append(angle)
            if -half <= angle <= half:
                b = min(n - 1, max(0, int((angle + half) / width)))
                covered.add(b)
                valid.append(b)
        ordered_angles = sorted(corner_angles)
        gaps = [(ordered_angles[(k+1) % 4] + (2*math.pi if k == 3 else 0)) - ordered_angles[k] for k in range(4)]
        cut = max(range(4), key=lambda k: gaps[k])
        lower = ordered_angles[(cut+1) % 4]
        upper = ordered_angles[cut]
        if upper < lower:
            upper += 2*math.pi
        covered = set()
        for shift in [-2*math.pi, 0, 2*math.pi]:
            left = max(-math.pi, lower+shift)
            right = min(math.pi, upper+shift)
            if right >= left:
                lo = min(n-1, max(0, int((left+math.pi)/width)))
                hi = min(n-1, max(0, int((right+math.pi)/width)))
                covered.update(range(lo, hi+1))
        objects.append((distance, int(row.track_id), str(row.class_name), rel,
                        min(corners_dist), covered))
    objects.sort(key=lambda item: item[0])
    target = next(o for o in objects if o[1] == partner_tid)
    distance, _, _, bearing, _, _ = target
    if abs(bearing) > half:
        return False, 'out_of_fov'
    if not sensor.near_blind_m < distance <= sensor.range_m:
        return False, 'out_of_range'
    target_bin = min(n - 1, max(0, int((bearing + math.pi) / width)))
    blockers = []
    for obj in objects:
        if obj[1] == partner_tid:
            break
        if obj[2] in VEHICLES and target_bin in obj[5]:
            blockers.append(obj[4])
    blocked = bool(blockers) and distance > min(blockers) + 0.5
    return not blocked, 'occluded' if blocked else 'visible'


def self_tests():
    # Complete poses are necessary; the anchor is never a visibility sample.
    shared = set(range(80, 101))
    assert complete_window(shared, 100, 2)
    assert len(range(80, 100)) == 20 and 100 not in range(80, 100)
    assert not complete_window(shared - {100}, 100, 2)
    assert not complete_window(shared - {90}, 100, 2)
    xy = np.column_stack([np.arange(21) * .3, np.zeros(21)])
    km = kinematics(xy, 2)
    assert all(abs(km[k] - 3) < 1e-12 for k in km if k != 'speed_change_mps')
    assert abs(km['speed_change_mps']) < 1e-12
    xy = np.column_stack([np.arange(21) ** 2 * .01, np.zeros(21)])
    km = kinematics(xy, 2)
    assert abs(km['initial_half_second_speed_mps'] - .5) < 1e-12
    assert abs(km['final_half_second_speed_mps'] - 3.5) < 1e-12
    assert abs(km['estimated_mean_speed_mps'] - 2) < 1e-12
    assert speed_bin(1.999) == '<2 m/s' and speed_bin(2) == '2–<5 m/s' and speed_bin(5) == '≥5 m/s'
    vm = visibility_metrics([True, False, False, True, False] * 2, 1)
    assert abs(vm['unavailable_time_s'] - .6) < 1e-12
    assert abs(vm['longest_unavailable_run_s'] - .2) < 1e-12
    columns = ['track_id', 'class_name', 'bbox_center_x', 'bbox_center_y', 'bbox_dx', 'bbox_dy', 'bbox_yaw']
    frame = pd.DataFrame([[1, 'car', 0, 0, 8, 2, 0], [2, 'pedestrian', 10, 0, .5, .5, 0]], columns=columns)
    sensor = SensorConfig(fov_deg=120, range_m=35)
    st = partner_status(frame, 1, 2, sensor)
    assert st['visible'] and st['occluded_by'] is None
    # Including the ego wrongly makes the synthetic partner disappear.
    assert not compute_ego_occlusion(0, 0, 0, frame, sensor)[2]['visible']
    assert reference_status(frame, 1, 2, sensor) == (True, 'visible')
    frame.loc[len(frame)] = [3, 'truck', 5, 0, 3, 2, 0]
    assert not partner_status(frame, 1, 2, sensor)['visible']
    for fov in FOVS:
        sensor = SensorConfig(fov_deg=fov, range_m=35)
        st = partner_status(frame, 1, 2, sensor)
        assert reference_status(frame, 1, 2, sensor) == (bool(st['visible']), st['reason'])
    return {'synthetic_window_off_by_one': 'passed', 'synthetic_kinematics': 'passed',
            'synthetic_self_exclusion': 'passed', 'synthetic_visibility_runs': 'passed',
            'synthetic_independent_reference': 'passed'}


def quantiles(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {'median': None, 'q25': None, 'q75': None}
    q = np.quantile(a, [.5, .25, .75])
    return dict(zip(('median', 'q25', 'q75'), map(float, q)))


def summary(group):
    out = {'n_ordered_perspectives': int(len(group)),
           'n_unordered_pairs': int(group.pair_key.nunique())}
    for col in ['estimated_mean_speed_mps', 'speed_change_mps',
                'initial_half_second_speed_mps', 'final_half_second_speed_mps',
                'net_displacement_speed_mps', 'tenth_second_chord_speed_mps', 'one_second_chord_speed_mps',
                'anchor_min_center_separation_m']:
        out[col] = quantiles(group[col])
    for col in ['anchor_first_shared', 'anchor_last_shared', 'anchor_flagged', 'post_anchor_1s_complete', 'strict_cpa_supported_pair']:
        out[col + '_n_ordered'] = int(group[col].sum())
        out[col + '_n_pairs'] = int(group.groupby('pair_key')[col].first().sum())
    for fov in FOVS:
        prefix = f'fov_{fov}'
        metrics = {}
        for name in ['visible_fraction', 'unavailable_time_s', 'longest_unavailable_run_s', 'all_visible', 'never_visible']:
            col = prefix + '_' + name
            metrics['mean_' + name] = float(group[col].mean()) if len(group) else None
            metrics['pair_balanced_mean_' + name] = float(group.groupby('pair_key')[col].mean().mean()) if len(group) else None
        metrics['longest_unavailable_run_s'] = quantiles(group[prefix + '_longest_unavailable_run_s'])
        out[prefix] = metrics
    out['cooperative_v2i'] = {'visible_fraction': 1.0, 'unavailable_time_s': 0.0,
                              'status': 'assumed ideal upper bound, not measured cooperative sensing'}
    return out


def subgroup_sets(frame):
    yield 'all', 'all', frame
    for group_by, col, labels in [('partner_group', 'partner_group', ['vehicle', 'VRU']),
                                  ('estimated_speed_bin', 'estimated_speed_bin', ['<2 m/s', '2–<5 m/s', '≥5 m/s'])]:
        for label in labels:
            yield group_by, label, frame.loc[frame[col] == label]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracks', type=Path)
    parser.add_argument('--near-misses', type=Path)
    parser.add_argument('--public-output', type=Path)
    parser.add_argument('--private-output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--frame-lo', type=int, default=DEFAULT_LO, help='First frame of the analysis interval (inclusive).')
    parser.add_argument('--frame-hi', type=int, default=DEFAULT_HI, help='Last frame of the analysis interval (inclusive).')
    args = parser.parse_args()
    LO, HI = args.frame_lo, args.frame_hi
    if LO > HI:
        parser.error('frame-lo must not exceed frame-hi')
    # The canonical 200 s interval has a pinned population and legacy comparison values.
    canonical = (LO, HI) == (DEFAULT_LO, DEFAULT_HI)
    tests = self_tests()
    if args.self_test and args.tracks is None:
        print(json.dumps(tests, indent=2)); return
    if any(getattr(args, k) is None for k in ['tracks', 'near_misses', 'public_output', 'private_output']):
        parser.error('all four input/output paths are required for analysis')
    private = args.private_output.resolve()
    if private == REPO or REPO in private.parents:
        raise ValueError('private output must be outside repository')
    public = args.public_output.resolve()
    if private == public or private in public.parents or public in private.parents:
        raise ValueError('private and public output trees must be separate')
    private.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    tracks_all = pd.read_parquet(args.tracks)
    tracks = tracks_all.loc[tracks_all.frame_idx.between(LO, HI)].copy()
    nm = pd.read_parquet(args.near_misses)
    if not nm.frame_idx.between(LO, HI).all():
        raise ValueError('pair-frame input is not restricted to the analysis interval')
    tracks['class_name'] = normalized(tracks.class_name)
    for c in ['class_a', 'class_b']:
        nm[c] = normalized(nm[c])
    if tracks.duplicated(['track_id', 'frame_idx']).any():
        raise ValueError('duplicate scene track/frame samples')
    if not np.isfinite(tracks[NUMERIC].to_numpy()).all() or (tracks[['bbox_dx', 'bbox_dy']] <= 0).any().any():
        raise ValueError('non-finite geometry or nonpositive box dimensions')
    if not set(tracks.class_name).issubset(CLASSES) or tracks.class_name.isna().any():
        raise ValueError('unknown or missing scene classes')
    if tracks.groupby('track_id').class_name.nunique().max() > 1:
        raise ValueError('changing classes need explicit adjudication')
    if tracks.get('is_placeholder', pd.Series(False, index=tracks.index)).any():
        raise ValueError('placeholder trajectories need explicit handling')
    keys = pd.DataFrame({'frame': nm.frame_idx, 'a': np.minimum(nm.track_id_a, nm.track_id_b), 'b': np.maximum(nm.track_id_a, nm.track_id_b)})
    if keys.duplicated().any():
        raise ValueError('duplicate unordered pair/frame selections')
    tbf = {int(f): g for f, g in tracks.groupby('frame_idx', sort=True)}
    tbt = {int(t): g.set_index('frame_idx').sort_index() for t, g in tracks.groupby('track_id', sort=True)}
    strict_rows = nm.ttc.notna() & np.isfinite(nm.ttc) & (nm.ttc > 0) & (nm.ttc <= 3) & nm.approaching & (nm.closest_sep <= 1.5)
    strict_pairs = {tuple(sorted((int(r.track_id_a), int(r.track_id_b)))) for r in nm.loc[strict_rows].itertuples(index=False)}
    ordered = set()
    flagged = {}
    mismatch = 0
    for r in nm.itertuples(index=False):
        a, b = int(r.track_id_a), int(r.track_id_b)
        pair = tuple(sorted((a, b)))
        flagged.setdefault(pair, set()).add(int(r.frame_idx))
        for tid, cls in [(a, r.class_a), (b, r.class_b)]:
            if tid not in tbt or r.frame_idx not in tbt[tid].index:
                raise ValueError('selected pair has a missing track sample')
            mismatch += int(tbt[tid].at[r.frame_idx, 'class_name'] != cls)
        if r.class_a in VEHICLES:
            ordered.add((a, b))
        if r.class_b in VEHICLES:
            ordered.add((b, a))
    if mismatch:
        raise ValueError('selection and trajectory classes disagree')
    pairs = sorted({tuple(sorted(p)) for p in ordered})
    if canonical and (len(nm) != 5985 or len(pairs) != 259 or len(ordered) != 354):
        raise ValueError('unexpected canonical input population')
    pair_info = {}
    for a, b in pairs:
        shared = sorted(set(tbt[a].index) & set(tbt[b].index))
        axy = tbt[a].loc[shared, ['bbox_center_x', 'bbox_center_y']].to_numpy()
        bxy = tbt[b].loc[shared, ['bbox_center_x', 'bbox_center_y']].to_numpy()
        distance = np.linalg.norm(axy - bxy, axis=1)
        i = int(np.argmin(distance))
        anchor = int(shared[i])
        pair_info[(a, b)] = {'anchor': anchor, 'shared': set(shared),
            'anchor_min_center_separation_m': float(distance[i]),
            'anchor_first_shared': anchor == shared[0], 'anchor_last_shared': anchor == shared[-1],
            'anchor_flagged': anchor in flagged[(a, b)], 'strict_cpa_supported_pair': (a, b) in strict_pairs,
            'post_anchor_1s_complete': all(f in shared for f in range(anchor, anchor + 11))}
    cache = {}
    sensors = {f: SensorConfig(fov_deg=f, range_m=35) for f in FOVS}
    def get_status(frame, ego, partner, fov):
        key = (frame, ego, fov)
        if key not in cache:
            ft = tbf[frame]
            ego_row = ft.loc[ft.track_id == ego].iloc[0]
            scene = ft.loc[ft.track_id != ego]
            assert ego not in scene.track_id.values
            cache[key] = compute_ego_occlusion(float(ego_row.bbox_center_x), float(ego_row.bbox_center_y),
                float(ego_row.bbox_yaw), scene, sensors[fov], VEHICLES)
        return cache[key][partner]
    baseline = {}
    baseline_visible_masks = {}
    candidate_rows = {}
    for fov in FOVS:
        statuses = []
        keys = []
        for r in nm.itertuples(index=False):
            perspectives = []
            if r.class_a in VEHICLES: perspectives.append((int(r.track_id_a), int(r.track_id_b)))
            if r.class_b in VEHICLES: perspectives.append((int(r.track_id_b), int(r.track_id_a)))
            for ego, partner in perspectives:
                statuses.append(get_status(int(r.frame_idx), ego, partner, fov))
                keys.append((int(r.frame_idx), ego, partner))
        candidate_rows[fov] = (keys, statuses)
        baseline_visible_masks[fov] = np.array([s['visible'] for s in statuses], dtype=bool)
        fraction = float(baseline_visible_masks[fov].mean())
        baseline[f'fov_{fov}'] = {'n_perspective_frames': len(statuses), 'visible_fraction': fraction,
            'visible_count': int(sum(s['visible'] for s in statuses)), 'reason_counts': dict(Counter(s['reason'] for s in statuses))}
        from ego_near_miss_sweep import run_ttc
        independently_selected = run_ttc(tracks_all, nm, float(fov), 'yaw')
        assert len(statuses) == len(independently_selected), 'candidate perspective count mismatch'
        assert not canonical or len(statuses) == 7605, 'unexpected canonical perspective count'
        assert int(independently_selected.visible.sum()) == int(sum(s['visible'] for s in statuses)), 'independent entrypoint visibility mismatch'
        if canonical:
            legacy = .4113 if fov == 120 else .9717
            baseline[f'fov_{fov}']['legacy_rounded_fraction'] = legacy
            baseline[f'fov_{fov}']['difference_from_legacy_rounded_fraction'] = fraction - legacy
        baseline[f'fov_{fov}']['independent_entrypoint_match'] = True
    tests['candidate_perspective_frame_nesting_violations'] = int(np.sum(baseline_visible_masks[120] & ~baseline_visible_masks[360]))
    assert tests['candidate_perspective_frame_nesting_violations'] == 0
    print('BASELINE', json.dumps(baseline), flush=True)
    # Private per-perspective-frame statuses support block-bootstrap uncertainty estimates.
    keys, st120 = candidate_rows[120]
    assert keys == candidate_rows[360][0]
    pd.DataFrame({'frame_idx': [k[0] for k in keys], 'ego_tid': [k[1] for k in keys], 'partner_tid': [k[2] for k in keys],
                  'fov_120_visible': [bool(s['visible']) for s in st120], 'fov_120_reason': [s['reason'] for s in st120],
                  'fov_360_visible': [bool(s['visible']) for s in candidate_rows[360][1]],
                  'fov_360_reason': [s['reason'] for s in candidate_rows[360][1]],
                  'partner_range_m': [float(s['range_m']) for s in st120]}
                 ).to_csv(private / 'candidate_perspective_frames.csv', index=False)
    del candidate_rows
    records, frame_records = [], []
    for ego, partner in sorted(ordered):
        pair = tuple(sorted((ego, partner)))
        info = pair_info[pair]
        anchor = info['anchor']
        for h in HORIZONS:
            if not complete_window(info['shared'], anchor, h):
                continue
            n = int(h / DT)
            fs = list(range(anchor - n, anchor))
            xy = tbt[ego].loc[fs + [anchor], ['bbox_center_x', 'bbox_center_y']].to_numpy()
            km = kinematics(xy, h)
            row = {'ego_tid': ego, 'partner_tid': partner, 'pair_key': f'{pair[0]}:{pair[1]}',
                   'horizon_s': h, 'anchor_frame': anchor, 'visibility_sample_count': n,
                   'pose_sample_count': n + 1, 'partner_class': str(tbt[partner].at[anchor, 'class_name']),
                   'partner_group': 'vehicle' if tbt[partner].at[anchor, 'class_name'] in VEHICLES else 'VRU',
                   **km, 'estimated_speed_bin': speed_bin(km['estimated_mean_speed_mps']),
                   'one_second_speed_bin': speed_bin(km['one_second_chord_speed_mps']),
                   **{k: v for k, v in info.items() if k not in ('anchor', 'shared')}}
            for fov in FOVS:
                statuses = [get_status(f, ego, partner, fov) for f in fs]
                for key, value in visibility_metrics([s['visible'] for s in statuses], h).items():
                    row[f'fov_{fov}_{key}'] = value
            records.append(row)
            for f in fs:
                fr = {'ego_tid': ego, 'partner_tid': partner, 'pair_key': row['pair_key'], 'horizon_s': h,
                      'frame_idx': f, 'lag_s': round((f - anchor) * DT, 1), 'anchor_frame': anchor,
                      'partner_group': row['partner_group'], 'estimated_speed_bin': row['estimated_speed_bin']}
                for fov in FOVS:
                    s = get_status(f, ego, partner, fov)
                    fr[f'fov_{fov}_visible'] = bool(s['visible'])
                    fr[f'fov_{fov}_reason'] = s['reason']
                frame_records.append(fr)
    windows = pd.DataFrame(records)
    frame_df = pd.DataFrame(frame_records)
    tests['temporal_sample_nesting_violations'] = int((frame_df.fov_120_visible & ~frame_df.fov_360_visible).sum())
    assert tests['temporal_sample_nesting_violations'] == 0
    windows.to_csv(private / 'ordered_perspective_windows.csv', index=False)
    frame_df.to_csv(private / 'ordered_perspective_frames.csv', index=False)
    pair_private = []
    for (a, b), info in pair_info.items():
        pair_private.append({'track_a': a, 'track_b': b, **{k: v for k, v in info.items() if k != 'shared'},
                             **{f'complete_{h}s': complete_window(info['shared'], info['anchor'], h) for h in HORIZONS}})
    pd.DataFrame(pair_private).to_csv(private / 'pair_eligibility.csv', index=False)
    # Deterministic subset spanning every horizon and both FOVs; independent
    # scalar construction checks the actual wrapper and sensor self-exclusion.
    unique_checks = frame_df[['frame_idx', 'ego_tid', 'partner_tid']].drop_duplicates().sort_values(['frame_idx', 'ego_tid', 'partner_tid'])
    subset = unique_checks.iloc[np.unique(np.linspace(0, len(unique_checks)-1, min(160, len(unique_checks))).astype(int))]
    ref_counts = Counter()
    for r in subset.itertuples(index=False):
        for fov in FOVS:
            expected = reference_status(tbf[r.frame_idx], r.ego_tid, r.partner_tid, sensors[fov])
            st = get_status(r.frame_idx, r.ego_tid, r.partner_tid, fov)
            assert expected == (bool(st['visible']), st['reason']), 'independent geometry mismatch'
            ref_counts[st['reason']] += 1
    tests.update({'independent_actual_geometry_checks': len(subset) * len(FOVS),
                  'independent_actual_reason_counts': dict(ref_counts), 'baseline_reproduction': 'passed'})
    cohorts = []
    common = set(windows.loc[windows.horizon_s == 3, 'pair_key'])
    for h in HORIZONS:
        cohort = windows.loc[windows.horizon_s == h]
        cohorts.append((f'eligible_{h}s', h, cohort))
        cohorts.append((f'common_3s_{h}s', h, cohort.loc[cohort.pair_key.isin(common)]))
    cohorts.append(('strict_cpa_supported_2s', 2, windows.loc[(windows.horizon_s == 2) & windows.strict_cpa_supported_pair]))
    cohorts.append(('anchor_flagged_2s', 2, windows.loc[(windows.horizon_s == 2) & windows.anchor_flagged]))
    cohorts.append(('post_anchor_continuity_2s', 2, windows.loc[(windows.horizon_s == 2) & windows.post_anchor_1s_complete]))
    # Reclassify only motion strata using 1 s chords; outcomes/cohort unchanged.
    one_second = windows.loc[windows.horizon_s == 2].copy()
    one_second['estimated_speed_bin'] = one_second.one_second_speed_bin
    cohorts.append(('one_second_speed_bins_2s', 2, one_second))
    summaries = {}
    flat, timecourse = [], []
    for name, h, cohort in cohorts:
        summaries[name] = {}
        for group_by, group_name, group in subgroup_sets(cohort):
            stats = summary(group)
            summaries[name][group_by + ':' + group_name] = stats
            for fov in FOVS:
                flat.append({'cohort': name, 'horizon_s': h, 'group_by': group_by, 'group': group_name,
                    'fov_deg': fov, 'n_ordered_perspectives': stats['n_ordered_perspectives'],
                    'n_unordered_pairs': stats['n_unordered_pairs'],
                    'median_estimated_speed_mps': stats['estimated_mean_speed_mps']['median'],
                    'q25_estimated_speed_mps': stats['estimated_mean_speed_mps']['q25'],
                    'q75_estimated_speed_mps': stats['estimated_mean_speed_mps']['q75'],
                    'median_speed_change_mps': stats['speed_change_mps']['median'],
                    **{k:v for k,v in stats[f'fov_{fov}'].items() if not isinstance(v, dict)}})
            if group.empty:
                continue
            selected = group[['ego_tid', 'partner_tid', 'horizon_s']]
            frames = frame_df.merge(selected, on=['ego_tid', 'partner_tid', 'horizon_s'], how='inner', validate='many_to_one')
            for lag, lag_group in frames.groupby('lag_s', sort=True):
                for fov in FOVS:
                    col = f'fov_{fov}_visible'
                    timecourse.append({'cohort': name, 'horizon_s': h, 'group_by': group_by, 'group': group_name,
                        'lag_s': float(lag), 'fov_deg': fov, 'n_ordered_perspectives': len(lag_group),
                        'n_unordered_pairs': int(lag_group.pair_key.nunique()),
                        'visible_fraction': float(lag_group[col].mean()),
                        'pair_balanced_visible_fraction': float(lag_group.groupby('pair_key')[col].mean().mean())})
    diagnostics = {'scene_rows': len(tracks), 'scene_frames': len(tbf), 'window_frame_count': HI-LO+1,
        'missing_scene_frame_count': HI-LO+1-len(tbf), 'selected_pair_frames': len(nm),
        'selected_unordered_vehicle_involved_pairs': len(pairs), 'selected_ordered_perspectives': len(ordered),
        'duplicate_scene_track_frames': 0, 'duplicate_selected_pair_frames': 0,
        'changing_class_tracks': 0, 'selection_vs_track_class_mismatches': 0,
        'nonfinite_geometry': 0, 'placeholder_rows': 0,
        'selected_pair_frames_missing_ttc': int(nm.ttc.isna().sum()),
        'selected_pair_frames_finite_ttc': int(np.isfinite(nm.ttc).sum()),
        'strict_cpa_qualifying_pair_frames': int(strict_rows.sum()),
        'strict_cpa_supported_vehicle_involved_pairs': int(sum(p in strict_pairs for p in pairs)),
        'primary_estimated_speed_min_mps': float(windows.loc[windows.horizon_s == 2, 'estimated_mean_speed_mps'].min()),
        'primary_estimated_speed_max_mps': float(windows.loc[windows.horizon_s == 2, 'estimated_mean_speed_mps'].max()),
        'primary_one_second_speed_bin_agreement_count': int((one_second.one_second_speed_bin == windows.loc[windows.horizon_s == 2, 'estimated_speed_bin']).sum()),
        'primary_one_second_speed_bin_agreement_denominator': len(one_second),
        'all_selected_pair_anchor_center_separation_m': quantiles([p['anchor_min_center_separation_m'] for p in pair_info.values()]),
        **{k + '_n_pairs': int(sum(p[k] for p in pair_info.values())) for k in ['anchor_first_shared','anchor_last_shared','anchor_flagged','post_anchor_1s_complete', 'strict_cpa_supported_pair']}}
    design = {
        'population': 'Canonical distance-or-CPA candidate vehicle-involved pairs; candidate status does not establish genuine near-collisions. Selection velocities and TTC are not used as behavioral outcomes.',
        'frame_window_inclusive': [LO, HI], 'frame_period_s': DT,
        'anchor': 'Earliest minimum measured center separation over all shared samples within the bounded analysis interval; retrospective observed minimum, not a collision deadline or guaranteed physical encounter minimum.',
        'eligibility': 'Both IDs at every sample anchor-H/0.1 through anchor inclusive; 2 s primary (21 poses, 20 strictly pre-anchor visibility samples).',
        'horizons_s': list(HORIZONS), 'primary_horizon_s': 2,
        'kinematics': 'Estimated mean ego speed: sum of nonoverlapping 0.5 s displacement chords divided by window duration. Initial/final speed: first/last 0.5 s displacement divided by 0.5 s. Speed change is descriptive, not a braking-response measure.',
        'speed_bins_mps': ['<2', '2–<5', '≥5'], 'partner_classes_at_anchor': {'vehicle':['car','truck'], 'VRU':['pedestrian','bicycle']},
        'visibility': 'Exact canonical compute_ego_occlusion with measured ego position/yaw, sensor offset, all scene objects, car/truck occluders, ego excluded from targets and blockers.',
        'sensors': {str(fov): asdict(sensors[fov]) for fov in FOVS},
        'unavailable_time': 'H × (1 - visible fraction); discrete sample-duration equivalent. Longest unavailable run = longest consecutive unavailable sample count × 0.1 s, not interpolated continuous blindness.',
        'weighting': 'Equal weight per ordered perspective within each cohort; sensitivity averages directions within each physical pair before averaging pairs. Dependence across overlapping windows and shared actors remains.',
        'sensitivity': '1/2/3 s eligible cohorts; same 3 s-eligible cohort for all horizons; primary 2 s windows additionally requiring both IDs anchor through anchor+1 s inclusive; strict CPA-supported pairs with any flagged row having finite 0<TCPA<=3 s, approaching, and closest_sep<=1.5 m; anchor-flagged subset; 1 s instead of 0.5 s chords for speed strata.',
        'cooperative_reference': 'Ideal V2I visibility = 1, assumed for every sample. No measured communications, perception errors, or cooperative control.',
        'uncertainty': 'Descriptive census of this selected single-recording cohort; no p-values, confidence intervals, independent-event interpretation, causal response, emissions, energy, travel-time, or safety-benefit estimate.',
    }
    manifest = {'script': {'file': Path(__file__).name, 'sha256': sha256(__file__)},
                'occlusion_module': {'file': 'parametric_ego_sweep.py', 'sha256': sha256(Path(__file__).with_name('parametric_ego_sweep.py'))},
                'inputs': [{'file': p.name, 'sha256': sha256(p)} for p in (args.tracks, args.near_misses)],
                'versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__},
                'reproduction': 'python code/simulation/compute_behavioral_observability.py --tracks /private/tracks.parquet --near-misses /private/near_misses.parquet --public-output /external/tits-results/temporal --private-output /external/tits-results/private_temporal'}
    result = {'design': design, 'provenance': manifest, 'validation': tests, 'diagnostics': diagnostics,
              'historical_baseline': baseline, 'cohorts': summaries}
    (public / 'behavioral_observability_summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    pd.DataFrame(flat).to_csv(public / 'aggregate_summary.csv', index=False)
    pd.DataFrame(timecourse).to_csv(public / 'aggregate_timecourse.csv', index=False)
    (public / 'design_and_validation.json').write_text(json.dumps({'design':design, 'provenance':manifest, 'validation':tests, 'diagnostics':diagnostics}, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    lines = ['# Descriptive motion-conditioned temporal observability', '',
        f'Retrospective trajectories from frames {LO}--{HI}; distance-or-CPA candidate pairs. Candidate status does not establish genuine near-collisions. The anchor is the observed minimum center separation, and can be censored by track/window boundaries. Visibility is evaluated strictly before the anchor.', '',
        '| Cohort | Ordered / unordered | 120° visible | 360° visible | 120° unavailable (s) | 360° unavailable (s) |',
        '|---|---:|---:|---:|---:|---:|']
    for name, h, _ in cohorts:
        s = summaries[name]['all:all']; a=s['fov_120']; b=s['fov_360']
        lines.append(f"| {name} | {s['n_ordered_perspectives']} / {s['n_unordered_pairs']} | {a['mean_visible_fraction']:.4f} | {b['mean_visible_fraction']:.4f} | {a['mean_unavailable_time_s']:.4f} | {b['mean_unavailable_time_s']:.4f} |")
    lines.extend(['', '## Primary 2 s descriptive subgroups', '',
        '| Subgroup | Ordered / unordered | 120° visible | 360° visible | Median estimated speed (m/s) |',
        '|---|---:|---:|---:|---:|'])
    for key,s in summaries['eligible_2s'].items():
        lines.append(f"| {key} | {s['n_ordered_perspectives']} / {s['n_unordered_pairs']} | {s['fov_120']['mean_visible_fraction']:.4f} | {s['fov_360']['mean_visible_fraction']:.4f} | {s['estimated_mean_speed_mps']['median']:.4f} |")
    lines.extend(['', '## Interpretation limits', '',
        '- Measured speed strata describe motion conditions; they do not demonstrate responses to visibility or cooperative sensing.',
        '- The cooperative 100% reference is assumed; availability deficits represent potential geometric information gaps, not measured benefit or additional reaction time.',
        '- Complete-window eligibility changes the selected cohort. Pair balancing does not remove dependence from shared actors or overlapping time periods.',
        '- Boundary-anchor and post-anchor-continuity diagnostics are provided because the observed minimum can be censored. No collision deadline is inferred.',
        '- No emissions, energy, travel-time, braking response, or crash reduction is estimated.', '',
        'See design_and_validation.json for exact definitions, input/code hashes, sensor parameters, integrity checks, and independent checks. The corrected perspective-frame results are checked against the independent ego-conflict analysis entry point; the legacy rounded values and changes are recorded separately in the baseline summary.', ''])
    (public / 'ANALYSIS_README.md').write_text('\n'.join(lines))
    print('PRIMARY', json.dumps(summaries['eligible_2s']['all:all']), flush=True)
    print('DIAGNOSTICS', json.dumps(diagnostics), flush=True)
    print('OUTPUT', public, flush=True)


if __name__ == '__main__':
    main()
