#!/usr/bin/env python3
"""Supplementary analyses of the PACO manuscript with beam-level ray casting.

The planar-shadow analysis reports several breakdowns beside the information objectives. This
script repeats them with the ray cast of compute_raycast_objectives.py (same beam pattern,
sensor position, range, beam threshold and blockers), so that they describe the main model:

  vehicles   every recorded car or truck as the ego vehicle over the full record
             (planar counterpart: reproduce_vehicle_egos.py);
  sample     the 800-frame, 60-pose sample: horizontal field of view, detector-score
             threshold and road-user class (sensitivity_sweep.py,
             compute_confidence_robustness.py, reproduce_spatial_variation.py);
  selection  the alternative crossing-time selection of vehicle-partner pairs on frames
             6001-8000 (ego_near_miss_sweep.py --with-pet);
  summarize  the three stages above, plus two analyses that need no new ray cast: the
             approach-grid pose exclusions and the additional temporal cohorts, both read
             from the private tables of compute_raycast_objectives.py.

Wherever the planar analysis has a published aggregate, the planar rule is evaluated in the
same code path and compared with it; the summary records each comparison. Private tables hold
frame and track identifiers and must not be published; the JSON summary holds aggregates only.
"""
from __future__ import annotations

import argparse
import csv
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
import compute_raycast_visibility as rc                       # noqa: E402
import ego_near_miss_sweep as crossing                        # noqa: E402
import parametric_ego_sweep as geometry                       # noqa: E402

CENTER, ZONE_RADIUS, NEAR_RADIUS, REGION_RADIUS = (7.5, 8.0), 20.0, 15.0, 28.0
FOVS = (60, 90, 120, 150, 180, 360)
TAUS = (0.30, 0.50, 0.70, 0.90)
CLASSES = ("car", "truck", "pedestrian", "bicycle")
VEHICLES = ("car", "truck")
CROSSING_WINDOW = (6001, 8000)
CTX: dict = {}


def _init(cfg):
    CTX.update(cfg=cfg, grid=rc.RayGrid(cfg["sensor"]),
               egos=[(x, y, h) for lane in geometry.DEFAULT_APPROACHES for x, y, h in lane.sample_positions()])


def cast(o, poses, fovs):
    """Beam counts per pose and object for each horizontal field of view in `fovs`."""
    import open3d as o3d
    cfg, grid = CTX["cfg"], CTX["grid"]
    n, p = len(o["cx"]), len(poses)
    origins = np.array([[*rc.sensor_xy(ex, ey, eh, geometry.SensorConfig()), cfg["sensor_h"]] for ex, ey, eh in poses])
    if n == 0:
        return {f: np.zeros((p, 0), dtype=np.int64) for f in fovs}, origins
    scene = o3d.t.geometry.RaycastingScene(nthreads=cfg["nthreads"])
    v, t = rc.box_mesh(o)
    scene.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(t))
    rays = np.empty((p, grid.n_el * grid.n_az, 6), dtype=np.float32)
    rays[:, :, :3] = origins.astype(np.float32)[:, None, :]
    for i, (_, _, eh) in enumerate(poses):
        rays[i, :, 3:] = grid.dirs(eh)
    ans = scene.cast_rays(o3d.core.Tensor(rays.reshape(-1, 6)), nthreads=cfg["nthreads"])
    t_hit = ans["t_hit"].numpy().reshape(p, grid.n_el, grid.n_az)
    prim = ans["primitive_ids"].numpy().reshape(p, grid.n_el, grid.n_az)
    rh = t_hit * grid.cos_el[None, :, None].astype(np.float32)
    ok = (prim != rc.INVALID) & (rh > cfg["near"]) & (rh <= cfg["rmax"])
    key = np.broadcast_to(np.arange(p, dtype=np.int64)[:, None, None], prim.shape) * n + (prim // 12).astype(np.int64)
    out = {}
    for f in fovs:
        m = ok if f >= 360 else ok & (np.abs(grid.az) <= math.radians(f / 2.0))[None, None, :]
        out[f] = np.bincount(key[m], minlength=p * n).reshape(p, n)
    return out, origins


# ---- recorded vehicles as ego ---------------------------------------------------------------
def vehicle_worker(task):
    frame, g = task
    cfg = CTX["cfg"]
    rows = []
    for ego in g[g["class_name"].isin(VEHICLES)].itertuples(index=False):
        scene = g[g["track_id"] != ego.track_id].reset_index(drop=True)
        pose = (float(ego.bbox_center_x), float(ego.bbox_center_y), float(ego.bbox_yaw))
        bearing = math.atan2(CENTER[1] - pose[1], CENTER[0] - pose[0])
        inbound = abs((bearing - pose[2] + math.pi) % (2 * math.pi) - math.pi) < math.pi / 2
        row = [frame, int(ego.track_id), math.hypot(pose[0] - CENTER[0], pose[1] - CENTER[1]), int(inbound), len(scene)]
        if len(scene):
            counts, _ = cast(rc.frame_objects(scene), [pose], (120, 360))
            row += [int((counts[120][0] >= cfg["k"]).sum()), int((counts[360][0] >= cfg["k"]).sum())]
            lab = rc.rule_labels(scene, *pose, cfg["sensor_h"])[1]
            row += [int((lab[120][0] == 2).sum()), int((lab[360][0] == 2).sum())]
        else:
            row += [0, 0, 0, 0]
        rows.append(row)
    return rows


def stage_vehicles(a, cfg):
    tracks = pd.read_parquet(a.tracks)
    tasks = [(int(f), g) for f, g in tracks.groupby("frame_idx")]
    if a.max_frames:
        tasks = tasks[:a.max_frames]
    rows = [r for chunk in run_pool(vehicle_worker, tasks, cfg, a.workers, "vehicles") for r in chunk]
    cols = ["frame_idx", "ego_tid", "ego_dist_to_center", "ego_inbound", "n_total", "ray_120", "ray_360", "planar_120", "planar_360"]
    pd.DataFrame(rows, columns=cols).sort_values(["frame_idx", "ego_tid"]).to_parquet(a.private_dir / "raycast_vehicle_egos.parquet", index=False)


# ---- 800-frame sample: field of view, score threshold, class ---------------------------------
def sample_worker(task):
    frame, g = task
    cfg = CTX["cfg"]
    g = g.reset_index(drop=True)
    n = len(g)
    cx, cy = g["bbox_center_x"].to_numpy(float), g["bbox_center_y"].to_numpy(float)
    zone = np.hypot(cx - CENTER[0], cy - CENTER[1]) <= ZONE_RADIUS
    score = g["score"].to_numpy(float)
    cls = g["class_name"].to_numpy()
    counts, origins = cast(rc.frame_objects(g), CTX["egos"], FOVS)
    near = np.hypot(cx[None, :] - origins[:, 0:1], cy[None, :] - origins[:, 1:2]) <= NEAR_RADIUS
    out = {"units": len(CTX["egos"]), "objects": n * len(CTX["egos"]), "fov": {}, "score": {}, "class": {}}
    for f in FOVS:
        vis = counts[f] >= cfg["k"]
        nn, zn = near.sum(1), int(zone.sum())
        ok = nn > 0
        out["fov"][f] = {"scene": float(vis.mean(1).sum()), "nearby": float(((vis & near).sum(1)[ok] / nn[ok]).sum()), "nearby_units": int(ok.sum()),
                         "zone": float((vis[:, zone].sum(1) / zn).sum()) if zn else 0.0, "zone_units": len(CTX["egos"]) if zn else 0}
    for f in (120, 360):
        vis = counts[f] >= cfg["k"]
        out["score"][f] = {t: int((vis & (score >= t)[None, :]).sum()) for t in TAUS}
        out["class"][f] = {c: int(vis[:, cls == c].sum()) for c in CLASSES}
    out["score"]["accepted"] = {t: int((score >= t).sum()) * len(CTX["egos"]) for t in TAUS}
    out["class"]["total"] = {c: int((cls == c).sum()) * len(CTX["egos"]) for c in CLASSES}
    return out


def stage_sample(a, cfg):
    tracks = pd.read_parquet(a.tracks)
    frames = np.sort(tracks.frame_idx.unique())
    frames = np.array(sorted(set(frames[np.linspace(0, len(frames) - 1, 800).astype(int)].tolist())))
    tasks = [(int(f), g) for f, g in tracks[tracks.frame_idx.isin(frames)].groupby("frame_idx")]
    parts = run_pool(sample_worker, tasks, cfg, a.workers, "sample")
    units, objects = sum(p["units"] for p in parts), sum(p["objects"] for p in parts)
    fov = {}
    for f in FOVS:
        fov[str(f)] = {"scene": sum(p["fov"][f]["scene"] for p in parts) / units,
                       "nearby": sum(p["fov"][f]["nearby"] for p in parts) / sum(p["fov"][f]["nearby_units"] for p in parts),
                       "conflict_zone": sum(p["fov"][f]["zone"] for p in parts) / sum(p["fov"][f]["zone_units"] for p in parts)}
    score = {f"{t:.2f}": {"baseline": sum(p["score"][120][t] for p in parts) / objects, "upgrade": sum(p["score"][360][t] for p in parts) / objects,
                          "infrastructure_accepted": sum(p["score"]["accepted"][t] for p in parts) / objects} for t in TAUS}
    classes = {}
    for c in CLASSES:
        total = sum(p["class"]["total"][c] for p in parts)
        classes[c] = {"observations": total, "baseline": sum(p["class"][120][c] for p in parts) / total, "upgrade": sum(p["class"][360][c] for p in parts) / total}
    out = {"cohort": {"frames": len(tasks), "poses_per_frame": 60, "frame_pose_units": units, "object_frame_pose_observations": objects},
           "field_of_view": {"weighting": "mean nonempty frame-pose fraction", "values": fov},
           "score_threshold": {"weighting": "pooled object-frame-pose observations; the reference and the blockers are not thresholded", "values": score},
           "road_user_class": {"weighting": "pooled object-frame-pose observations within each class", "values": classes}}
    (a.private_dir / "sample_part.json").write_text(json.dumps(out, indent=2) + "\n")


# ---- alternative crossing-time selection -----------------------------------------------------
def stage_selection(a, cfg):
    tracks = pd.read_parquet(a.tracks)
    tracks["class_name"] = tracks["class_name"].str.lower().str.replace("bike", "bicycle")
    conflicts = crossing._mine_pet_conflicts(tracks, *CROSSING_WINDOW, d_cross_m=2.0, pet_thresh_s=5.0)
    by_frame = {int(f): g for f, g in tracks[tracks.frame_idx.isin({c["eval_frame"] for c in conflicts})].groupby("frame_idx")}
    _init(cfg)
    rows = []
    for c in conflicts:
        g = by_frame[c["eval_frame"]]
        ego = g[g.track_id == c["ego_tid"]].iloc[0]
        scene = g[g.track_id != c["ego_tid"]].reset_index(drop=True)
        pose = (float(ego.bbox_center_x), float(ego.bbox_center_y), float(ego.bbox_yaw))
        j = int(np.nonzero(scene.track_id.to_numpy() == c["partner_tid"])[0][0])
        counts, _ = cast(rc.frame_objects(scene), [pose], (120, 360))
        lab = rc.rule_labels(scene, *pose, cfg["sensor_h"])[1]
        rows.append([int(counts[120][0, j] >= cfg["k"]), int(counts[360][0, j] >= cfg["k"]), int(lab[120][0][j] == 2), int(lab[360][0][j] == 2)])
    r = np.array(rows)
    out = {"window_frames": list(CROSSING_WINDOW), "rule": "ordered vehicle-partner pairs within 30 m at a shared frame whose paths pass within 2 m "
           "with a time gap of at most 5 s; scored at the shared frame of minimum center separation",
           "ordered_pairs": int(len(r)), "raycast": {"baseline_visible": int(r[:, 0].sum()), "upgrade_visible": int(r[:, 1].sum())},
           "planar_same_code_path": {"baseline_visible": int(r[:, 2].sum()), "upgrade_visible": int(r[:, 3].sum())}}
    (a.private_dir / "selection_part.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


# ---- summary ---------------------------------------------------------------------------------
def unit_means(table, mask=None):
    z = table if mask is None else table.loc[mask]
    out = {"n_configurations": int(len(z))}
    for key in ("scene", "nearby", "conflict_zone"):
        v = z.loc[z[key + "_total"] > 0]
        out[key] = {"baseline": float((v[key + "_b"] / v[key + "_total"]).mean()), "upgrade": float((v[key + "_u"] / v[key + "_total"]).mean())}
    return out


def stage_summarize(a, cfg):
    d, obj = a.analysis_dir, a.objectives_private_dir
    checks = {}
    # recorded vehicles
    v = pd.read_parquet(a.private_dir / "raycast_vehicle_egos.parquet")
    published = json.loads((d / "vehicle_as_ego.json").read_text())
    subsets = {"all": np.ones(len(v), bool), "within28m": (v.ego_dist_to_center <= REGION_RADIUS).to_numpy(),
               "inbound_within28m": ((v.ego_dist_to_center <= REGION_RADIUS) & (v.ego_inbound == 1)).to_numpy()}
    vehicles, ok = {}, True
    for name, m in subsets.items():
        z = v.loc[m & (v.n_total > 0).to_numpy()]
        mean = lambda col: float((z[col] / z.n_total).mean())
        vehicles[name] = {"n_ego_observations": int(m.sum()), "raycast": {"baseline": mean("ray_120"), "upgrade": mean("ray_360")},
                          "planar_same_code_path": {"baseline": mean("planar_120"), "upgrade": mean("planar_360")}}
        for fov, col in ((120, "planar_120"), (360, "planar_360")):
            ref = published[f"{fov}_yaw"][name]
            ok &= ref["n_ego_observations"] == int(m.sum()) and abs(ref["intersection_wide_visibility"] - mean(col)) < 5.1e-5
    checks["planar_vehicle_egos_match_main_analysis"] = bool(ok)
    checks["vehicle_egos_lost_baseline_observations"] = int((v.ray_120 > v.ray_360).sum())
    # sample
    sample = json.loads((a.private_dir / "sample_part.json").read_text())
    with (d / "sensitivity_summary.csv").open() as fh:
        planar_fov = {str(int(float(r["fov_deg"]))): float(r["scene"]) for r in csv.DictReader(fh) if r["fov_deg"] != "fov_deg" and float(r["range_m"]) == 35.0}
    for f, e in sample["field_of_view"]["values"].items():
        e["planar_scene"] = planar_fov[f]
    conf = json.loads((d / "confidence_rerun.json").read_text())
    for t, e in sample["score_threshold"]["values"].items():
        i = conf["thresholds"].index(float(t))
        e["planar"] = {"baseline": conf["series"]["forward120"][i], "upgrade": conf["series"]["surround360"][i]}
        assert abs(conf["series"]["v2i"][i] - e["infrastructure_accepted"]) < 1e-12, t
    classes = {r["road_user_class"]: r for r in json.loads((d / "spatial_class_variation.json").read_text())["road_user_classes"]}
    for c, e in sample["road_user_class"]["values"].items():
        e["planar"] = {"baseline": classes[c]["baseline"], "upgrade": classes[c]["upgrade"]}
        assert classes[c]["counts"]["total"] == e["observations"], c
    checks["sample_reference_cohort_matches_planar_analysis"] = sample["cohort"]["object_frame_pose_observations"] == conf["n_object_frame_ego_observations"]
    fv = sample["field_of_view"]["values"]
    checks["field_of_view_monotone"] = all(fv[str(x)][k] <= fv[str(y)][k] + 1e-12 for x, y in zip(FOVS, FOVS[1:]) for k in ("scene", "nearby", "conflict_zone"))
    # crossing-time selection
    selection = json.loads((a.private_dir / "selection_part.json").read_text())
    pet = json.loads((d / "ego_near_miss_observability.json").read_text())["pet_cross_check"]
    n = selection["ordered_pairs"]
    checks["planar_crossing_selection_matches_main_analysis"] = bool(
        n == pet["fov_120"]["n_conflict_pairs"] and abs(selection["planar_same_code_path"]["baseline_visible"] / n - pet["fov_120"]["partner_visible_rate"]) < 5.1e-5
        and abs(selection["planar_same_code_path"]["upgrade_visible"] / n - pet["fov_360"]["partner_visible_rate"]) < 5.1e-5)
    # approach-grid pose exclusions (no new ray cast)
    key = ["frame_idx", "approach_index", "ego_x", "ego_y"]         # the last poses of three approaches coincide
    masks = pd.read_parquet(d / "private_grid/grid_geometry_masks_private.parquet")
    masks[["ego_x", "ego_y"]] = masks[["ego_x", "ego_y"]].round(6)
    masks["approach_index"] = masks.approach.map({lane.name: float(i) for i, lane in enumerate(geometry.DEFAULT_APPROACHES)})
    poses = {}
    ref = {r["subset"]: r for r in json.loads((d / "grid_attribution_sensitivity.json").read_text())["results"]}
    names = {"all": "all", "sensor_outside_vehicle_footprints": "sensor_outside_all_vehicle_footprints", "center_clearance_4m": "center_clearance_4m"}
    ok = True
    for model, file in (("raycast", "raycast_per_configuration.parquet"), ("planar_same_code_path", "planar_check_per_configuration.parquet")):
        t = pd.read_parquet(obj / file)
        t[["ego_x", "ego_y"]] = t[["ego_x", "ego_y"]].round(6)
        t = t.merge(masks[key + ["sensor_inside_vehicle_box", "clearance4m_keep"]], on=key, how="left", validate="one_to_one")
        assert t.sensor_inside_vehicle_box.notna().all()
        sel = {"all": None, "sensor_outside_vehicle_footprints": ~t.sensor_inside_vehicle_box.astype(bool), "center_clearance_4m": t.clearance4m_keep.astype(bool)}
        for name, m in sel.items():
            poses.setdefault(name, {})[model] = unit_means(t, m)
            if model.startswith("planar"):
                r = ref[names[name]]
                pub = {x["task_id"]: x for x in r["tasks"]}
                ok &= r["n_configurations"] == poses[name][model]["n_configurations"]
                ok &= all(abs(pub[k][f] - poses[name][model][k][f]) < 1e-9 for k in ("scene", "nearby", "conflict_zone") for f in ("baseline", "upgrade"))
    checks["planar_pose_exclusions_match_main_analysis"] = bool(ok)
    # additional temporal cohorts (no new ray cast)
    rows = pd.read_parquet(obj / "raycast_partner_frames.parquet")
    rows["b"] = (rows.beams_120 >= cfg["k"]).astype(float)
    rows["u"] = (rows.beams_360 >= cfg["k"]).astype(float)
    temp = pd.read_csv(d / "private_temporal/ordered_perspective_frames.csv").merge(rows, on=["frame_idx", "ego_tid", "partner_tid"], how="left", validate="many_to_one")
    assert temp.b.notna().all()
    wkey = ["ego_tid", "partner_tid", "horizon_s", "anchor_frame"]
    win = temp.groupby(wkey, as_index=False).agg(b=("b", "mean"), u=("u", "mean"), pb=("planar_120", "mean"), pu=("planar_360", "mean"))
    flags = pd.read_csv(d / "private_temporal/ordered_perspective_windows.csv")
    win = flags[wkey + ["pair_key", "strict_cpa_supported_pair", "anchor_flagged", "post_anchor_1s_complete",
                        "fov_120_visible_fraction", "fov_360_visible_fraction"]].merge(win, on=wkey, how="left", validate="one_to_one")
    assert win.b.notna().all()
    checks["planar_temporal_windows_match_main_analysis"] = bool(np.allclose(win.pb, win.fov_120_visible_fraction, atol=1e-12)
                                                                 and np.allclose(win.pu, win.fov_360_visible_fraction, atol=1e-12))
    common = set(win.loc[win.horizon_s == 3, "pair_key"])
    cohorts = []
    for h in (1, 2, 3):
        c = win.loc[win.horizon_s == h]
        cohorts += [(f"eligible_{h}s", c), (f"common_3s_{h}s", c.loc[c.pair_key.isin(common)])]
    two = win.loc[win.horizon_s == 2]
    cohorts += [("strict_cpa_supported_2s", two.loc[two.strict_cpa_supported_pair]), ("anchor_flagged_2s", two.loc[two.anchor_flagged]),
                ("post_anchor_continuity_2s", two.loc[two.post_anchor_1s_complete])]
    with (d / "temporal/aggregate_summary.csv").open() as fh:
        pub = {(r["cohort"], r["fov_deg"]): r for r in csv.DictReader(fh) if r["group_by"] == "all"}
    temporal, ok = {}, True
    for name, c in cohorts:
        temporal[name] = {"n_ordered_perspectives": int(len(c)), "n_unordered_pairs": int(c.pair_key.nunique()),
                          "raycast": {"baseline": float(c.b.mean()), "upgrade": float(c.u.mean())},
                          "planar": {"baseline": float(c.pb.mean()), "upgrade": float(c.pu.mean())}}
        for fov, col in (("120", "pb"), ("360", "pu")):
            r = pub[(name, fov)]
            ok &= int(r["n_ordered_perspectives"]) == len(c) and int(r["n_unordered_pairs"]) == c.pair_key.nunique()
            ok &= abs(float(r["mean_visible_fraction"]) - float(c[col].mean())) < 1e-9
    checks["planar_temporal_cohorts_match_main_analysis"] = bool(ok)
    out = {"description": "Supplementary PACO analyses with beam-level ray casting as the visibility model, beside their planar values.",
           "settings": {"sensor": rc.BEAMS[cfg["sensor"]]["label"], "visible_if_beams_at_least": cfg["k"], "blockers": "all recorded boxes",
                        "sensor_height_m": cfg["sensor_h"], "range_m": cfg["rmax"], "near_blind_m": cfg["near"], "ground": "flat; box spans 0..bbox_dz"},
           "checks": checks, "recorded_vehicle_viewpoints": {"weighting": "mean fraction per vehicle-frame observation with at least one other road user", "subsets": vehicles},
           "sample": sample, "crossing_time_selection": selection, "pose_exclusions": poses, "temporal_cohorts": temporal,
           "provenance": {"script_sha256": rc.sha256(Path(__file__)), "raycast_module_sha256": rc.sha256(Path(rc.__file__)),
                          "tracks_sha256": rc.sha256(a.tracks), "main_analysis_attribution_sha256": rc.sha256(d / "information_attribution.json")}}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "raycast_supplement.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps(checks, indent=1))
    print("wrote", a.out_dir / "raycast_supplement.json")


def run_pool(worker, tasks, cfg, workers, label):
    t0, out = time.monotonic(), []
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, tasks, chunksize=8)):
            out.append(r)
            if (i + 1) % 4000 == 0:
                print(f"{label} {i + 1}/{len(tasks)} frames, {time.monotonic() - t0:.0f} s", flush=True)
    print(f"{label} done: {len(tasks)} frames, {time.monotonic() - t0:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["vehicles", "sample", "selection", "summarize"])
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--analysis-dir", type=Path, required=True, help="outputs of run_tits.sh for the same tracks")
    ap.add_argument("--objectives-private-dir", type=Path, required=True, help="private directory of compute_raycast_objectives.py (run with --check-planar)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--private-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: limit the number of frames of the vehicles stage")
    a = ap.parse_args()
    package = Path(__file__).resolve().parents[2]
    for p in (a.out_dir.resolve(), a.private_dir.resolve()):
        if p == package or package in p.parents:
            ap.error("outputs must be outside the source checkout")
    a.private_dir.mkdir(parents=True, exist_ok=True)
    # The settings of the main ray-cast analysis; they are fixed here so that this script cannot drift from it.
    cfg = {"sensor": "os1_128", "k": 5, "sensor_h": 1.8, "rmax": 35.0, "near": 1.5, "nthreads": a.threads_per_worker}
    {"vehicles": stage_vehicles, "sample": stage_sample, "selection": stage_selection, "summarize": stage_summarize}[a.stage](a, cfg)


if __name__ == "__main__":
    main()
