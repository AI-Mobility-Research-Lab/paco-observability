#!/usr/bin/env python3
"""All PACO information objectives with beam-level ray casting as the visibility model.

The objectives, eligible targets, weights and bootstrap are those of the main analysis
(reproduce_tits_attribution.py, compute_behavioral_observability.py and
bootstrap_tits_uncertainty.py). Only the rule that decides whether an onboard sensor
observes a road user changes: a road user is observable when at least K beams of a
nominal LiDAR pattern reach its recorded 3D box first (compute_raycast_visibility.py).
The 120 degree baseline uses the beams within 60 degrees of the heading.

Stages (grid and partner write a private table that summarize reads):
  grid      fixed approach-grid poses: scene-wide, nearby, conflict-zone and third-party
            conflict objectives (one row per frame and pose);
  partner   recorded vehicle egos: the ego conflict-partner frames and the samples of the
            temporal look-back windows (one row per frame, ego and partner);
  summarize estimates with the estimators of the main analysis, block-bootstrap intervals,
            and the planar values of the main analysis side by side; also the cause shares,
            candidate subsets, window variation, look-back time courses and the attribution
            list read by the figure scripts;
  sweep     the grid objectives on the 800-frame sample for other beam thresholds, ranges,
            sensor heights and beam patterns.

--check-planar also evaluates the planar rule inside the same code path and compares it
with the tables of the main analysis, which checks targets, poses and aggregation.
Private tables hold frame and track identifiers and must not be published; the JSON
summary holds aggregates only.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction"))
import bootstrap_tits_uncertainty as boot                     # noqa: E402
import compute_raycast_visibility as rc                       # noqa: E402
import parametric_ego_sweep as geometry                       # noqa: E402
import reproduce_tits_attribution as official                 # noqa: E402

ZONE_CENTER, ZONE_RADIUS, NEAR_RADIUS = (7.5, 8.0), 20.0, 15.0
GRID_COLUMNS = ["frame_idx", "approach_index", "ego_x", "ego_y", "scene_total", "scene_b", "scene_u",
                "nearby_total", "nearby_b", "nearby_u", "conflict_zone_total", "conflict_zone_b", "conflict_zone_u",
                "pairs_total", "both_b", "both_u", "any_b", "any_u", "lost"]
CTX: dict = {}


def _init(cfg):
    CTX.update(cfg=cfg, grid=rc.RayGrid(cfg["sensor"]),
               egos=[(ai, x, y, h) for ai, lane in enumerate(geometry.DEFAULT_APPROACHES) for x, y, h in lane.sample_positions()],
               planar=geometry.SensorConfig(fov_deg=360, range_m=200))


def _cast(o, poses):
    """Beam counts on every object from every pose: (P, n) arrays for 360 and 120 degrees."""
    cfg = CTX["cfg"]
    origins = np.array([[*rc.sensor_xy(ex, ey, eh, geometry.SensorConfig()), cfg["sensor_h"]] for ex, ey, eh in poses])
    c360, c120, _ = rc.cast(o, origins, [eh for _, _, eh in poses], CTX["grid"], cfg["near"], cfg["rmax"], cfg["nthreads"])
    return c360, c120, origins


def grid_worker(task):
    frame, g, pairs = task
    cfg = CTX["cfg"]
    g = g.reset_index(drop=True)
    tid = g["track_id"].to_numpy(np.int64)
    cx, cy = g["bbox_center_x"].to_numpy(float), g["bbox_center_y"].to_numpy(float)
    zone = np.hypot(cx - ZONE_CENTER[0], cy - ZONE_CENTER[1]) <= ZONE_RADIUS
    c360, c120, origins = _cast(rc.frame_objects(g), [(x, y, h) for _, x, y, h in CTX["egos"]])
    index = {int(t): j for j, t in enumerate(tid)}
    pa = np.array([index[a] for a, _ in pairs], dtype=int)
    pb = np.array([index[b] for _, b in pairs], dtype=int)
    ray, planar = [], []
    for i, (ai, ex, ey, eh) in enumerate(CTX["egos"]):
        dist = np.hypot(cx - origins[i, 0], cy - origins[i, 1])
        near = dist <= NEAR_RADIUS

        def row(base, up):
            return [frame, ai, ex, ey, len(g), base.sum(), up.sum(), near.sum(), (base & near).sum(), (up & near).sum(),
                    zone.sum(), (base & zone).sum(), (up & zone).sum(), len(pairs),
                    (base[pa] & base[pb]).sum(), (up[pa] & up[pb]).sum(), (base[pa] | base[pb]).sum(), (up[pa] | up[pb]).sum(),
                    (base & ~up).sum()]

        ray.append(row(c120[i] >= cfg["k"], c360[i] >= cfg["k"]))
        if cfg["check_planar"]:
            vis = geometry.compute_ego_occlusion(ex, ey, eh, g, CTX["planar"])
            if list(vis) != [int(t) for t in tid]:        # the engine returns range order; realign by track
                order = np.array([index[int(t)] for t in vis])
            else:
                order = np.arange(len(tid))
            d = np.empty(len(tid)); b = np.empty(len(tid)); a = np.zeros(len(tid), bool)
            d[order] = [x["range_m"] for x in vis.values()]
            b[order] = [x["bearing_rel_deg"] for x in vis.values()]
            a[order] = [x["visible"] for x in vis.values()]
            if not np.allclose(d, dist, atol=1e-9):
                raise RuntimeError("sensor range differs from the main analysis")
            up = a & (d <= 35)
            planar.append(row(up & (np.abs(np.radians(b)) <= math.radians(120) / 2), up))
    return np.array(ray, float), np.array(planar, float)


def partner_worker(task):
    """One frame: beam counts on each requested partner from each requested ego vehicle."""
    frame, g, wanted = task                       # wanted: {ego_tid: [partner_tid, ...]}
    cfg = CTX["cfg"]
    rows = []
    for ego, partners in wanted.items():
        er = g[g["track_id"] == ego]
        scene = g[g["track_id"] != ego].reset_index(drop=True)
        if er.empty or scene.empty:
            continue
        er = er.iloc[0]
        pose = (float(er.bbox_center_x), float(er.bbox_center_y), float(er.bbox_yaw))
        c360, c120, _ = _cast(rc.frame_objects(scene), [pose])
        tid = scene["track_id"].to_numpy()
        lab = rc.rule_labels(scene, *pose, cfg["sensor_h"])[1] if cfg["check_planar"] else None
        for partner in partners:
            j = np.nonzero(tid == partner)[0]
            if j.size == 0:
                continue
            j = int(j[0])
            r = [frame, ego, partner, int(c120[0, j]), int(c360[0, j])]
            if lab is not None:
                r += [int(lab[120][0][j] == 2), int(lab[360][0][j] == 2)]
            rows.append(r)
    return rows


def run_pool(worker, tasks, cfg, workers, label):
    t0, out = time.monotonic(), []
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, tasks, chunksize=8)):
            out.append(r)
            if (i + 1) % 2000 == 0:
                print(f"{label} {i + 1}/{len(tasks)} frames, {time.monotonic() - t0:.0f} s", flush=True)
    print(f"{label} done: {len(tasks)} frames, {time.monotonic() - t0:.0f} s", flush=True)
    return out


def grid_tasks(a, sample):
    tracks = pd.read_parquet(a.tracks)
    nm = pd.read_parquet(a.candidates)
    frames = np.sort(tracks.frame_idx.unique())
    if sample:
        frames = np.array(sorted(set(frames[np.linspace(0, len(frames) - 1, 800).astype(int)].tolist())))
    if a.max_frames:
        frames = frames[:a.max_frames]
    pairs = {int(f): list(zip(g.track_id_a.astype(int), g.track_id_b.astype(int))) for f, g in nm.groupby("frame_idx")}
    tasks = []
    for f, g in tracks[tracks.frame_idx.isin(frames)].groupby("frame_idx"):
        ids = set(g.track_id)
        tasks.append((int(f), g, [(x, y) for x, y in pairs.get(int(f), []) if x in ids and y in ids]))
    return tasks


def stage_grid(a, cfg):
    out = run_pool(grid_worker, grid_tasks(a, a.sample_only), cfg, a.workers, "grid")
    key = ["frame_idx", "approach_index", "ego_x", "ego_y"]
    ray = pd.DataFrame(np.concatenate([r for r, _ in out]), columns=GRID_COLUMNS).sort_values(key).reset_index(drop=True)
    ray.to_parquet(a.private_dir / "raycast_per_configuration.parquet", index=False)
    if cfg["check_planar"]:
        planar = pd.DataFrame(np.concatenate([p for _, p in out]), columns=GRID_COLUMNS).sort_values(key).reset_index(drop=True)
        planar.to_parquet(a.private_dir / "planar_check_per_configuration.parquet", index=False)


def stage_partner(a, cfg):
    tracks = pd.read_parquet(a.tracks)
    cand = pd.read_csv(a.analysis_dir / "private_temporal/candidate_perspective_frames.csv", usecols=["frame_idx", "ego_tid", "partner_tid"])
    temp = pd.read_csv(a.analysis_dir / "private_temporal/ordered_perspective_frames.csv", usecols=["frame_idx", "ego_tid", "partner_tid"])
    want = pd.concat([cand, temp]).drop_duplicates()
    if a.max_frames:
        want = want[want.frame_idx.isin(np.sort(want.frame_idx.unique())[:a.max_frames])]
    by_frame = {int(f): {int(e): q.partner_tid.astype(int).tolist() for e, q in g.groupby("ego_tid")} for f, g in want.groupby("frame_idx")}
    tasks = [(int(f), g, by_frame[int(f)]) for f, g in tracks[tracks.frame_idx.isin(by_frame)].groupby("frame_idx")]
    out = run_pool(partner_worker, tasks, cfg, a.workers, "partner")
    cols = ["frame_idx", "ego_tid", "partner_tid", "beams_120", "beams_360"] + (["planar_120", "planar_360"] if cfg["check_planar"] else [])
    rows = pd.DataFrame([r for chunk in out for r in chunk], columns=cols)
    if len(rows) != len(want):
        raise RuntimeError(f"{len(want) - len(rows)} requested ego-partner frames could not be evaluated")
    rows.to_parquet(a.private_dir / "raycast_partner_frames.parquet", index=False)


def entry(X, replicates, seed):
    e = boot.block_entry(X, replicates, seed)
    ref = e["reference_block_s"]                 # None when the frame interval is too short for any block length
    return {"estimate": e["estimate"], "ci95": e["block_ci95"][str(ref)] if ref else None, "block_s": ref,
            "ci95_infrastructure_complementary_by_block_s": {k: v["infrastructure_complementary"] for k, v in e["block_ci95"].items()}}


STATUS = ("visible", "out_of_fov", "out_of_range", "not_reached")


def status_shares(df, k):
    """First applicable status under the ray cast. Field of view and range are tested on the
    target center as in the main analysis; not_reached means in coverage with fewer than k beams."""
    out = {}
    for fov in (120, 360):
        reason = df[f"fov_{fov}_reason"].to_numpy()
        s = np.where(df[f"beams_{fov}"].to_numpy() >= k, "visible",
                     np.where(reason == "out_of_fov", "out_of_fov", np.where(reason == "out_of_range", "out_of_range", "not_reached")))
        out[f"fov_{fov}"] = {name: float((s == name).mean()) for name in STATUS}
    return out


def partner_details(a, cfg, d, cand, temp, win, lo, hi):
    """Ego conflict-partner breakdowns that the main analysis reports for the planar rule."""
    k = cfg["k"]
    pair = lambda x, y: np.minimum(x, y).astype(str) + ":" + np.maximum(x, y).astype(str)
    cand = cand.assign(pair_key=pair(cand.ego_tid, cand.partner_tid))
    nm = pd.read_parquet(a.candidates)
    nm["pair_key"] = pair(nm.track_id_a, nm.track_id_b)
    static = (np.hypot(nm.vx_a, nm.vy_a) < 0.3) | (np.hypot(nm.vx_b, nm.vy_b) < 0.3)
    nm["both_moving"] = ~static
    nm["cpa_supported"] = nm.ttc.notna() & (nm.ttc > 0) & (nm.ttc <= 3) & (nm.closest_sep <= 1.5)
    merged = cand.merge(nm[["frame_idx", "pair_key", "both_moving", "cpa_supported"]], on=["frame_idx", "pair_key"], how="left", validate="many_to_one")
    assert merged.both_moving.notna().all()
    subsets = {}
    for name, mask in (("all_candidates", np.ones(len(merged), bool)), ("both_moving_at_least_0p3_mps", merged.both_moving.to_numpy(bool)),
                       ("cpa_within_3s_and_1p5m", merged.cpa_supported.to_numpy(bool))):
        z = merged.loc[mask]
        e = entry(boot.frame_sums(z, "frame_idx", ["b", "u", "n"], lo, hi), a.replicates, a.seed)
        e["pair_cluster_ci95"] = boot.pair_cluster(z, ["b", "u", "n"], a.replicates, a.seed)
        subsets[name] = {**e, "n_units": int(len(z)), "n_unordered_pairs": int(z.pair_key.nunique()), "share_of_perspective_frames": float(mask.mean()),
                         "status_fractions": status_shares(z, k), "median_partner_range_m": float(z.partner_range_m.median())}
    two = win.loc[win.horizon_s == 2]
    rows, n_windows = [], (hi - lo + 1) // boot.WINDOW_FRAMES
    for i in range(n_windows):
        p = cand.loc[(cand.frame_idx - lo) // boot.WINDOW_FRAMES == i]
        t = two.loc[(two.anchor_frame - lo) // boot.WINDOW_FRAMES == i]
        rows.append({"ego_partner_n": int(len(p)), "temporal_partner_n": int(len(t)),
                     "ego_partner_baseline": float(p.b.mean()), "ego_partner_upgrade": float(p.u.mean()),
                     "temporal_partner_baseline": float(t.b.mean()), "temporal_partner_upgrade": float(t.u.mean())})
    w = pd.DataFrame(rows)
    spread = {}
    for label in ("ego_partner", "temporal_partner"):
        for name, values in (("baseline", w[label + "_baseline"]), ("infrastructure_complementary", 1 - w[label + "_upgrade"])):
            spread[f"{label}_{name}"] = {"min": float(values.min()), "median": float(values.median()), "max": float(values.max())}
    thresholds = {}
    for kk in (1, 3, 5, 10, 20):
        tb = (temp.loc[temp.horizon_s == 2, "beams_120"] >= kk).mean(); tu = (temp.loc[temp.horizon_s == 2, "beams_360"] >= kk).mean()
        thresholds[str(kk)] = {"ego_partner": {"baseline": float((cand.beams_120 >= kk).mean()), "upgrade": float((cand.beams_360 >= kk).mean())},
                               "temporal_partner_2s": {"baseline": float(tb), "upgrade": float(tu)}}
    agree = {}
    if "planar_360" in cand:
        for fov in (120, 360):
            r, pl = cand[f"beams_{fov}"].to_numpy() >= k, cand[f"planar_{fov}"].to_numpy() == 1
            agree[f"fov_{fov}"] = {"both_visible": float((r & pl).mean()), "raycast_only": float((r & ~pl).mean()),
                                   "planar_only": float((~r & pl).mean()), "neither": float((~r & ~pl).mean())}
    return {"candidate_subsets": subsets, "window_variation": {"window_frames": boot.WINDOW_FRAMES, "complete_windows": n_windows, "windows": rows, "range": spread},
            "beam_threshold_sensitivity": thresholds, "planar_versus_raycast_frames": agree}


def write_timecourse(out_dir, temp, win):
    """Look-back time courses in the layout read by generate_tits_sensitivity_temporal.py (aggregates only)."""
    curve, summary = [], []
    for horizon in sorted(win.horizon_s.unique()):
        t, w = temp.loc[temp.horizon_s == horizon], win.loc[win.horizon_s == horizon]
        head = {"cohort": f"eligible_{int(horizon)}s", "horizon_s": int(horizon), "group_by": "all", "group": "all"}
        n = {"n_ordered_perspectives": int(len(w)), "n_unordered_pairs": int(t.pair_key.nunique())}
        for lag, g in t.groupby("lag_s"):
            for fov, col in ((120, "b"), (360, "u")):
                curve.append({**head, "lag_s": float(lag), "fov_deg": fov, **n, "visible_fraction": float(g[col].mean())})
        for fov, col in ((120, "b"), (360, "u")):
            summary.append({**head, "fov_deg": fov, **n, "mean_visible_fraction": float(w[col].mean()),
                            "mean_unavailable_time_s": float(horizon * (1 - w[col].mean()))})
    (out_dir / "temporal").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curve).to_csv(out_dir / "temporal/aggregate_timecourse.csv", index=False, float_format="%.17g")
    pd.DataFrame(summary).to_csv(out_dir / "temporal/aggregate_summary.csv", index=False, float_format="%.17g")


def by_approach(table):
    names = [lane.name for lane in geometry.DEFAULT_APPROACHES]
    out = {}
    for i, g in table.loc[table.scene_total > 0].groupby("approach_index"):
        out[names[int(i)]] = {"baseline": float((g.scene_b / g.scene_total).mean()), "upgrade": float((g.scene_u / g.scene_total).mean()),
                              "n_configurations": int(len(g))}
    return out


def stage_summarize(a, cfg):
    d = a.analysis_dir
    published = {t["task_id"]: t for t in json.loads((d / "information_attribution.json").read_text())["tasks"]}
    unc = json.loads((d / "uncertainty.json").read_text())
    lo, hi = json.loads((d / "temporal/behavioral_observability_summary.json").read_text())["design"]["frame_window_inclusive"]
    ray = pd.read_parquet(a.private_dir / "raycast_per_configuration.parquet")
    full_record = int(ray.frame_idx.nunique()) == json.loads((d / "information_attribution.json").read_text())["provenance"]["frame_count"]
    checks = {"nested_lost_units_raycast": int(ray.lost.sum()),
              "monotone_scopes": all(bool((ray[k + "_b"] <= ray[k + "_u"]).all()) for k in ("scene", "nearby", "conflict_zone", "both", "any"))}
    tasks = {}
    point = {t["task_id"]: t for t in official.summarize(ray)}
    s_lo, s_hi = int(ray.frame_idx.min()), int(ray.frame_idx.max())
    for key in ("scene", "nearby", "conflict_zone"):
        z = ray.loc[ray[key + "_total"] > 0]
        z = pd.DataFrame({"frame_idx": z.frame_idx, "b": z[key + "_b"] / z[key + "_total"], "u": z[key + "_u"] / z[key + "_total"], "n": 1.0})
        tasks[key] = entry(boot.frame_sums(z, "frame_idx", ["b", "u", "n"], s_lo, s_hi), a.replicates, a.seed)
        tasks[key]["n_units"] = point[key]["n_units"]
    inside = ray.loc[ray.frame_idx.between(lo, hi)]
    for key in ("both", "any"):
        tasks["third_party_" + key] = entry(boot.frame_sums(inside, "frame_idx", [key + "_b", key + "_u", "pairs_total"], lo, hi), a.replicates, a.seed)
        tasks["third_party_" + key]["n_units"] = point["third_party_" + key]["n_units"]
    for key in ("scene", "nearby", "conflict_zone", "third_party_both", "third_party_any"):
        for f in ("baseline", "upgrade"):
            assert abs(tasks[key]["estimate"][f] - point[key][f]) < 1e-9, (key, f)

    rows = pd.read_parquet(a.private_dir / "raycast_partner_frames.parquet")
    rows["b"] = (rows.beams_120 >= cfg["k"]).astype(float)
    rows["u"] = (rows.beams_360 >= cfg["k"]).astype(float)
    checks["nested_lost_units_raycast"] += int((rows.b > rows.u).sum())
    keys = ["frame_idx", "ego_tid", "partner_tid"]
    cand = pd.read_csv(d / "private_temporal/candidate_perspective_frames.csv").merge(rows, on=keys, how="left", validate="one_to_one")
    temp = pd.read_csv(d / "private_temporal/ordered_perspective_frames.csv").merge(rows, on=keys, how="left", validate="many_to_one")
    partner_complete = not cand.b.isna().any() and not temp.b.isna().any()
    if partner_complete:
        cand["n"] = 1.0
        tasks["ego_partner"] = entry(boot.frame_sums(cand, "frame_idx", ["b", "u", "n"], lo, hi), a.replicates, a.seed)
        tasks["ego_partner"]["n_units"] = int(len(cand))
        win = temp.groupby(["ego_tid", "partner_tid", "horizon_s", "anchor_frame"], as_index=False).agg(b=("b", "mean"), u=("u", "mean"), samples=("b", "size"))
        details = partner_details(a, cfg, d, cand, temp, win, lo, hi)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        write_timecourse(a.out_dir, temp, win)
        temporal = {}
        for horizon in sorted(win.horizon_s.unique()):
            w = win.loc[win.horizon_s == horizon].assign(n=1.0)
            assert (w.samples == 10 * horizon).all()
            e = entry(boot.frame_sums(w, "anchor_frame", ["b", "u", "n"], lo, hi), a.replicates, a.seed)
            e["n_units"] = int(len(w))
            e["mean_unavailable_s"] = {"baseline": float(horizon * (1 - w.b.mean())), "upgrade": float(horizon * (1 - w.u.mean()))}
            temporal[str(int(horizon))] = e
        tasks["temporal_partner"] = temporal["2"]
        tasks["temporal_partner_other_horizons"] = {h: e for h, e in temporal.items() if h != "2"}
        details["temporal_horizons"] = temporal
        if "planar_360" in rows:
            checks["planar_partner_frames_match_main_analysis"] = bool(
                (cand.planar_120 == cand.fov_120_visible.astype(int)).all() and (cand.planar_360 == cand.fov_360_visible.astype(int)).all())
            checks["planar_temporal_samples_match_main_analysis"] = bool(
                (temp.planar_120 == temp.fov_120_visible.astype(int)).all() and (temp.planar_360 == temp.fov_360_visible.astype(int)).all())
    check_path = a.private_dir / "planar_check_per_configuration.parquet"
    if check_path.is_file():
        mine = pd.read_parquet(check_path)
        ref = pd.read_parquet(d / "paired_per_configuration.parquet")
        ref = ref[ref.frame_idx.isin(mine.frame_idx.unique())].sort_values(["frame_idx", "approach_index", "ego_x", "ego_y"]).reset_index(drop=True)
        approach_planar = by_approach(mine)
        checks["planar_grid_rows_compared"] = int(len(mine))
        checks["planar_grid_columns_identical_to_main_analysis"] = {
            c: bool(len(mine) == len(ref) and np.array_equal(mine[c].to_numpy(), ref[c].to_numpy())) for c in GRID_COLUMNS}

    comparison = {}
    for key, e in tasks.items():
        if key not in published:
            continue
        p, pu = published[key], unc["tasks"][key]
        ref = str(pu["reference_block_s"])
        comparison[key] = {
            "label": p["label"],
            "planar_main_analysis": {f: p[f] for f in boot.FIELDS} | {"ci95_infrastructure_complementary": pu["block_ci95"][ref]["infrastructure_complementary"]},
            "raycast": e["estimate"] | {f"ci95_{f}": (e["ci95"][f] if e["ci95"] else None) for f in boot.FIELDS}
                       | {"ci95_infrastructure_complementary_by_block_s": e["ci95_infrastructure_complementary_by_block_s"]},
            "n_units": e["n_units"]}
    out = {"description": "PACO information objectives with beam-level ray casting as the visibility model, beside the planar values of the main analysis.",
           "settings": {"sensor": rc.BEAMS[cfg["sensor"]]["label"],
                        "visible_if_beams_at_least": cfg["k"], "blockers": "all recorded boxes", "sensor_height_m": cfg["sensor_h"],
                        "range_m": cfg["rmax"], "near_blind_m": cfg["near"], "baseline": "beams within 60 degrees of the heading",
                        "ground": "flat; box spans 0..bbox_dz", "bootstrap_replicates": a.replicates, "bootstrap_seed": a.seed},
           "coverage": {"grid_frames": int(ray.frame_idx.nunique()), "grid_configurations": int(len(ray)), "full_record": full_record,
                        "ego_partner_and_temporal_complete": partner_complete},
           "provenance": {"script_sha256": rc.sha256(Path(__file__)), "raycast_module_sha256": rc.sha256(Path(rc.__file__)),
                          "tracks_sha256": rc.sha256(a.tracks), "candidates_sha256": rc.sha256(a.candidates),
                          "main_analysis_attribution_sha256": rc.sha256(d / "information_attribution.json")},
           "checks": checks, "comparison": comparison,
           "temporal_other_horizons_raycast": tasks.get("temporal_partner_other_horizons"),
           "scene_by_approach": {"raycast": by_approach(ray)} | ({"planar": approach_planar} if check_path.is_file() else {}),
           "ego_partner_details": details if partner_complete else None}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = "raycast_objectives.json" if full_record else "raycast_objectives_partial.json"
    (a.out_dir / name).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    if full_record and partner_complete:
        # Attribution list in the layout of information_attribution.json, read by generate_tits_attribution.py.
        listing = [{"task_id": key, "label": v["label"], **{f: v["raycast"][f] for f in boot.FIELDS}, "cooperative": 1.0, "unobserved": 0.0,
                    "lost": 0.0, "weighting": published[key]["weighting"], "n_units": v["n_units"]} for key, v in comparison.items()]
        (a.out_dir / "information_attribution_raycast.json").write_text(json.dumps(
            {"description": "PACO three-way attribution with beam-level ray casting as the visibility model.", "tasks": listing,
             "provenance": out["provenance"] | {"settings": out["settings"]}}, indent=2) + "\n")
    print(json.dumps({"checks": checks, "comparison": {k: {"planar": [round(v["planar_main_analysis"][f], 4) for f in ("baseline", "upgrade", "infrastructure_complementary")],
                                                          "raycast": [round(v["raycast"][f], 4) for f in ("baseline", "upgrade", "infrastructure_complementary")]}
                                                      for k, v in comparison.items()}}, indent=1))
    print("wrote", a.out_dir / name)


SWEEP = [("reference", {}), ("beams_at_least_1", {"k": 1}), ("beams_at_least_3", {"k": 3}), ("beams_at_least_10", {"k": 10}),
         ("beams_at_least_20", {"k": 20}), ("range_50m", {"rmax": 50.0}), ("range_75m", {"rmax": 75.0}),
         ("sensor_height_1p5m", {"sensor_h": 1.5}), ("sensor_height_2p1m", {"sensor_h": 2.1}),
         ("beams_32", {"sensor": "hdl_32e"}), ("beams_16", {"sensor": "vlp_16"})]


def stage_sweep(a, cfg):
    """Grid objectives on the 800-frame sample of the main analysis, one setting changed at a time."""
    tasks = grid_tasks(a, True)
    variants = {}
    for name, change in SWEEP:
        c = cfg | change | {"check_planar": False}
        out = run_pool(grid_worker, tasks, c, a.workers, name)
        ray = pd.DataFrame(np.concatenate([r for r, _ in out]), columns=GRID_COLUMNS)
        assert int(ray.lost.sum()) == 0, name
        variants[name] = {"setting": {"sensor": rc.BEAMS[c["sensor"]]["label"], "visible_if_beams_at_least": c["k"], "range_m": c["rmax"],
                                      "sensor_height_m": c["sensor_h"]},
                          "objectives": {t["task_id"]: {f: t[f] for f in ("baseline", "upgrade", "infrastructure_complementary")} for t in official.summarize(ray)}}
    out = {"description": "Ray-cast grid objectives on the 800-frame sample, one setting changed at a time; point estimates.",
           "cohort": {"frames": len(tasks), "poses_per_frame": 60, "blockers": "all recorded boxes", "near_blind_m": cfg["near"]},
           "variants": variants,
           "provenance": {"script_sha256": rc.sha256(Path(__file__)), "raycast_module_sha256": rc.sha256(Path(rc.__file__)),
                          "tracks_sha256": rc.sha256(a.tracks), "candidates_sha256": rc.sha256(a.candidates)}}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "raycast_sample_sensitivity.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for name, v in variants.items():
        print(f"{name:20s} " + "  ".join(f"{k} {o['upgrade']:.4f}" for k, o in v["objectives"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["grid", "partner", "summarize", "sweep"])
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--analysis-dir", type=Path, required=True, help="outputs of run_tits.sh for the same tracks and candidates")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--private-dir", type=Path, required=True)
    ap.add_argument("--sensor", default="os1_128", choices=list(rc.BEAMS))
    ap.add_argument("--min-beams", type=int, default=5)
    ap.add_argument("--sensor-h", type=float, default=1.8)
    ap.add_argument("--range-m", type=float, default=35.0)
    ap.add_argument("--near-blind-m", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--sample-only", action="store_true", help="grid stage on the 800-frame sample of the main analysis")
    ap.add_argument("--max-frames", type=int, default=0, help="debug: limit the number of frames")
    ap.add_argument("--check-planar", action="store_true", help="also evaluate the planar rule and compare with the main analysis")
    ap.add_argument("--replicates", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261124)
    a = ap.parse_args()
    package = Path(__file__).resolve().parents[2]
    for p in (a.out_dir.resolve(), a.private_dir.resolve()):
        if p == package or package in p.parents:
            ap.error("outputs must be outside the source checkout")
    a.private_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"sensor": a.sensor, "k": a.min_beams, "sensor_h": a.sensor_h, "rmax": a.range_m, "near": a.near_blind_m,
           "nthreads": a.threads_per_worker, "check_planar": a.check_planar}
    {"grid": stage_grid, "partner": stage_partner, "summarize": stage_summarize, "sweep": stage_sweep}[a.stage](a, cfg)


if __name__ == "__main__":
    main()
