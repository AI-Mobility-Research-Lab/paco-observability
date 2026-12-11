#!/usr/bin/env python3
"""Recompute matched-sample spatial, road-user class and blocker diagnostics.

Outputs contain aggregates only. Shadow attribution uses the nearest stored
planar blocker, not an estimate of causal effects or physical obstruction area.
"""
from pathlib import Path
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
import numpy as np
import pandas as pd
from _reproduction_paths import parser, prepare

CLASSES = ('car', 'truck', 'pedestrian', 'bicycle')
BLOCKERS = ('car', 'truck')
SCOPES = ('scene', 'nearby', 'conflict_zone')
COUNTS = ('total', 'baseline_visible', 'upgrade_visible', 'baseline_occluded',
          'upgrade_occluded', 'baseline_out_fov', 'baseline_out_range', 'upgrade_out_range')
CTX = {}


def initialize(source_dir, egos):
    sys.path.insert(0, str(source_dir))
    import parametric_ego_sweep as geometry
    CTX.update(engine=geometry, egos=egos,
               sensor=geometry.SensorConfig(fov_deg=360, range_m=35))


def work(frame):
    counts = np.zeros((len(CLASSES), len(COUNTS)), dtype=np.int64)
    # Eligible configurations, sum baseline ratio, sum upgrade ratio, object count.
    spatial = np.zeros((len(CTX['egos']), len(SCOPES), 4), dtype=float)
    # FoV index, blocker class, [occluded target count, distinct blocker-pose count].
    shadows = np.zeros((2, len(BLOCKERS), 2), dtype=np.int64)
    classes = {int(r.track_id): str(r.class_name) for r in frame.itertuples(index=False)}
    zones = {int(r.track_id): math.hypot(r.bbox_center_x-7.5, r.bbox_center_y-8) <= 20
             for r in frame.itertuples(index=False)}
    for pi, (_, _, ex, ey, heading) in enumerate(CTX['egos']):
        result = CTX['engine'].compute_ego_occlusion(ex, ey, heading, frame, CTX['sensor'])
        denominator = np.zeros(3, dtype=np.int64)
        baseline_count = np.zeros(3, dtype=np.int64)
        upgrade_count = np.zeros(3, dtype=np.int64)
        blocker_targets = [{}, {}]
        for tid, status in result.items():
            in_fov = abs(math.radians(status['bearing_rel_deg'])) <= math.radians(120)/2
            upgraded = bool(status['visible'])
            baseline = upgraded and in_fov
            upgraded_occluded = status['reason'] == 'occluded'
            baseline_occluded = upgraded_occluded and in_fov
            ci = CLASSES.index(status['class_name'])
            counts[ci] += (1, baseline, upgraded, baseline_occluded, upgraded_occluded,
                           not in_fov, in_fov and status['reason'] == 'out_of_range',
                           status['reason'] == 'out_of_range')
            membership = np.array([True, status['range_m'] <= 15, zones[tid]], dtype=bool)
            denominator += membership
            baseline_count += membership * baseline
            upgrade_count += membership * upgraded
            for fi, occluded in enumerate((baseline_occluded, upgraded_occluded)):
                if occluded:
                    blocker = status['occluded_by']
                    assert blocker is not None and classes[blocker] in BLOCKERS
                    blocker_targets[fi][blocker] = blocker_targets[fi].get(blocker, 0) + 1
        for si, total in enumerate(denominator):
            if total:
                spatial[pi, si] = (1, baseline_count[si]/total, upgrade_count[si]/total, total)
        for fi, blockers in enumerate(blocker_targets):
            for blocker, hidden in blockers.items():
                bi = BLOCKERS.index(classes[blocker])
                shadows[fi, bi] += (hidden, 1)
    return counts, spatial, shadows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scope_summary(rows):
    summaries = []
    for scope, (n, baseline_sum, upgrade_sum, n_objects) in zip(SCOPES, rows):
        baseline = baseline_sum/n if n else None
        upgrade = upgrade_sum/n if n else None
        summaries.append(dict(scope=scope, n_configurations=int(n),
            n_object_frame_pose_memberships=int(n_objects), baseline=baseline, upgrade=upgrade,
            onboard_recoverable=upgrade-baseline if n else None,
            infrastructure_complementary=1-upgrade if n else None))
    return summaries


def main():
    ap = parser(__doc__)
    ap.add_argument('--sensitivity-provenance', type=Path,
                    help='Defaults to OUT_DIR/sensitivity_provenance.json; exact sample match is required.')
    args = prepare(ap.parse_args())
    started = time.monotonic()
    reference_path = args.sensitivity_provenance or args.out_dir/'sensitivity_provenance.json'
    reference = json.loads(reference_path.read_text())
    tracks = pd.read_parquet(args.tracks)
    if tracks.duplicated(['frame_idx', 'track_id']).any():
        raise ValueError('duplicate reference object/frame units')
    if not set(tracks.class_name).issubset(CLASSES):
        raise ValueError('unknown class; explicitly normalize input before analysis')
    frames = np.sort(tracks.frame_idx.unique())
    if len(frames) < 800:
        raise ValueError('this matched-sample recipe requires at least 800 frames')
    sample = frames[np.linspace(0, len(frames)-1, 800).astype(int)]
    assert sample.tolist() == reference['frame_ids'], 'sensitivity sample mismatch'
    assert sha(args.tracks) == reference['provenance']['tracks_sha256'], 'input hash mismatch'
    sys.path.insert(0, str(args.source_dir))
    import parametric_ego_sweep as geometry
    assert sha(geometry.__file__) == reference['provenance']['geometry_sha256'], 'geometry mismatch'
    egos = [(lane.name, gi, x, y, h) for lane in geometry.DEFAULT_APPROACHES
            for gi, (x, y, h) in enumerate(lane.sample_positions())]
    groups = [g for _, g in tracks[tracks.frame_idx.isin(sample)].groupby('frame_idx', sort=True)]
    counts = np.zeros((len(CLASSES), len(COUNTS)), dtype=np.int64)
    spatial = np.zeros((len(egos), len(SCOPES), 4), dtype=float)
    shadows = np.zeros((2, len(BLOCKERS), 2), dtype=np.int64)
    # Ordered imap gives deterministic floating-point accumulation across worker counts.
    with mp.Pool(args.n_procs, initializer=initialize, initargs=(args.source_dir, egos)) as pool:
        for c, s, o in pool.imap(work, groups, chunksize=8):
            counts += c
            spatial += s
            shadows += o
    assert np.array_equal(counts[:, 1]+counts[:, 3]+counts[:, 5]+counts[:, 6], counts[:, 0])
    assert np.array_equal(counts[:, 2]+counts[:, 4]+counts[:, 7], counts[:, 0])
    assert int(shadows[0, :, 0].sum()) == int(counts[:, 3].sum())
    assert int(shadows[1, :, 0].sum()) == int(counts[:, 4].sum())
    per_class = []
    for cls, row in zip(CLASSES, counts):
        total = int(row[0]); b, u = int(row[1]), int(row[2])
        per_class.append(dict(road_user_class=cls, counts=dict(zip(COUNTS, map(int, row))),
            baseline=b/total if total else None, upgrade=u/total if total else None,
            onboard_recoverable=(u-b)/total if total else None,
            infrastructure_complementary=(total-u)/total if total else None))
    per_pose = [dict(approach=name, grid_index=gi, ego_x=ex, ego_y=ey,
                    ego_heading_deg=math.degrees(h), scopes=scope_summary(spatial[pi]))
                for pi, (name, gi, ex, ey, h) in enumerate(egos)]
    by_approach = [dict(approach=name, scopes=scope_summary(spatial[[i for i,e in enumerate(egos) if e[0]==name]].sum(axis=0)))
                   for name in ('north', 'south', 'east', 'west')]
    blocker_summary = []
    for fi, fov in enumerate((120, 360)):
        for bi, cls in enumerate(BLOCKERS):
            hidden, occurrences = map(int, shadows[fi, bi])
            blocker_summary.append(dict(fov_deg=fov, blocker_class=cls,
                occluded_target_count=hidden, blocker_pose_occurrences_with_shadow=occurrences,
                mean_targets_per_shadow_casting_blocker_pose=hidden/occurrences if occurrences else None))
    overall = scope_summary(spatial.sum(axis=0))
    # Compare only to an already available matching sensitivity CSV; new values remain direct reruns.
    sensitivity_csv = reference_path.with_name('sensitivity_summary.csv')
    source = pd.read_csv(sensitivity_csv)
    for fo, field in [(120, 'baseline'), (360, 'upgrade')]:
        ref = source[(source.fov_deg==fo) & (source.range_m==35)].iloc[0]
        for summary in overall:
            assert abs(summary[field]-ref[summary['scope']]) < 1e-12, 'spatial aggregate mismatch'
    result = dict(design=dict(sample_frames=len(sample), ego_poses_per_frame=len(egos),
        configurations=len(sample)*len(egos), object_frame_pose_memberships=int(counts[:,0].sum()),
        class_weighting='pooled object-frame-pose memberships within each class',
        spatial_weighting='mean per nonempty frame-pose ratio within each fixed pose or approach; identical support across FoVs',
        shadow_definition='Each occluded target is attributed to the stored nearest planar blocker; count each blocker once per frame-pose and FoV if it hides at least one eligible target.',
        diagnostic_limit='Descriptive association conditional on this sample, pose grid, candidate FoV/range and nearest-corner planar model; not physical shadow area and not standardized for viewpoint, vehicle position, size or traffic conditions; does not establish a causal effect of adding trucks.',
        fov_deg=[120,360], range_m=35, theta_bins_full_circle=1080),
        overall=overall, road_user_classes=per_class, by_approach=by_approach,
        by_fixed_pose=per_pose, occluder_classes=blocker_summary,
        checks=dict(sensitivity_sample_exact_match=True, sensitivity_aggregate_match=True,
            status_counts_conserved=True, occluder_counts_conserved=True),
        provenance=dict(tracks_sha256=sha(args.tracks), geometry_sha256=sha(geometry.__file__),
            script_sha256=sha(__file__), sensitivity_provenance_sha256=sha(reference_path),
            sample_sha256=hashlib.sha256(json.dumps(sample.tolist(), separators=(',',':')).encode()).hexdigest(),
            versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__),
            elapsed_seconds=time.monotonic()-started))
    path = args.out_dir/'spatial_class_variation.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(road_user_classes=per_class, occluder_classes=blocker_summary, overall=overall), indent=2))
    print('Wrote', path, 'in', round(time.monotonic()-started, 2), 'seconds')


if __name__ == '__main__':
    main()
