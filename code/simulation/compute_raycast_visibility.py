#!/usr/bin/env python3
"""Beam-level ray casting check of the PACO visibility rules on recorded trajectories.

The paper decides visibility with a planar angular-shadow rule (and, as a
sensitivity check, a nearest-blocker height test). This script replaces that
decision with a simulated spinning LiDAR: every beam of a nominal beam table is
cast against the recorded 3D boxes with Open3D's RaycastingScene, and a road
user counts as observed when at least k returns land on its box.

It answers two questions on the same poses and targets as the paper:
  1. How well do the planar rule and the vertical check agree with the
     beam-level result (precision, recall, Cohen's kappa)?
  2. What do the scene-wide and conflict-partner observabilities become under
     the beam-level definition?

Two blocker sets are evaluated so the effect of the rule's simplifications can
be separated:
  A  every recorded box blocks beams (cars, trucks, pedestrians, bicycles);
  B  only cars and trucks block beams, as in the planar rule.

Scope: this is a comparison between geometric models on the same boxes and the
same roadside reference. It is not a validation against a measured onboard
point cloud. Boxes rest on a flat ground plane with their recorded height, as
in the vertical check. Beam tables are nominal; there is no noise, dropout,
beam divergence, motion distortion or static scenery.

Row-level outputs contain per-object records and stay private. Only the JSON
summary holds aggregates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parametric_ego_sweep import SensorConfig, DEFAULT_APPROACHES  # noqa: E402
from compute_3d_occlusion_comparison import classify_frame  # noqa: E402

OCCLUDERS = ("car", "truck")
EGO_CLASSES = ("car", "truck")
CLASSES = ("car", "truck", "pedestrian", "bicycle")
THRESHOLDS = (1, 5, 10)
FOVS = (120, 360)
INVALID = np.uint32(4294967295)

# Nominal beam tables: evenly spaced elevation angles and azimuth steps at 10 Hz.
BEAMS = {
    "os1_128": {"label": "128 beams, -22.5..+22.5 deg, 1024 azimuth steps (Ouster OS1-128 nominal)",
                "elev_deg": np.linspace(-22.5, 22.5, 128), "n_az": 1024},
    "hdl_32e": {"label": "32 beams, -30.67..+10.67 deg, 2160 azimuth steps (Velodyne HDL-32E nominal)",
                "elev_deg": np.linspace(-30.67, 10.67, 32), "n_az": 2160},
    "vlp_16": {"label": "16 beams, -15..+15 deg, 1800 azimuth steps (Velodyne VLP-16 nominal)",
               "elev_deg": np.linspace(-15.0, 15.0, 16), "n_az": 1800},
}
# Evenly spaced stand-ins for the vehicle LiDARs of public datasets. The real units space
# their beams unevenly inside the same vertical field of view, so these are approximations.
DATASET_BEAMS = {
    "uniform_40": {"label": "40 beams evenly spaced over -25..+15 deg, 1800 azimuth steps "
                            "(approximation of the Hesai Pandar40 used in DAIR-V2X)",
                   "elev_deg": np.linspace(-25.0, 15.0, 40), "n_az": 1800},
    "uniform_128": {"label": "128 beams evenly spaced over -25..+15 deg, 1800 azimuth steps "
                             "(approximation of the RoboSense Ruby Plus used in V2X-Real)",
                    "elev_deg": np.linspace(-25.0, 15.0, 128), "n_az": 1800},
}

TRI = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1],
                [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]], dtype=np.uint32)
LOCAL = np.array([[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]])


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class RayGrid:
    """Structured beam grid: rows are elevation angles, columns are relative azimuths."""

    def __init__(self, key):
        spec = {**BEAMS, **DATASET_BEAMS}[key]
        self.key = key
        self.el = np.radians(np.asarray(spec["elev_deg"], dtype=np.float64))
        self.n_el = self.el.size
        self.n_az = int(spec["n_az"])
        self.daz = 2.0 * math.pi / self.n_az
        self.az = -math.pi + (np.arange(self.n_az) + 0.5) * self.daz
        self.cos_el = np.cos(self.el)
        self.sin_el = np.sin(self.el)
        self.fov120 = np.abs(self.az) <= math.radians(60.0)
        self._dirs = {}

    def dirs(self, heading):
        """World-frame unit directions, shape (n_el * n_az, 3), float32."""
        key = round(float(heading), 12)
        d = self._dirs.get(key)
        if d is None:
            a = self.az + heading
            d = np.empty((self.n_el, self.n_az, 3), dtype=np.float32)
            d[..., 0] = self.cos_el[:, None] * np.cos(a)[None, :]
            d[..., 1] = self.cos_el[:, None] * np.sin(a)[None, :]
            d[..., 2] = self.sin_el[:, None]
            d = d.reshape(-1, 3)
            if len(self._dirs) < 8:        # the fixed grid has four headings; do not cache arbitrary yaws
                self._dirs[key] = d
        return d


def box_mesh(o):
    """Triangle mesh of all boxes in `o`; triangle index // 12 is the object index."""
    n = len(o["cx"])
    c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
    lx = LOCAL[None, :, 0] * o["dx"][:, None]
    ly = LOCAL[None, :, 1] * o["dy"][:, None]
    px = o["cx"][:, None] + lx * c[:, None] - ly * s[:, None]
    py = o["cy"][:, None] + lx * s[:, None] + ly * c[:, None]
    v = np.empty((n, 8, 3), dtype=np.float32)
    v[:, :4, 0] = px; v[:, 4:, 0] = px
    v[:, :4, 1] = py; v[:, 4:, 1] = py
    v[:, :4, 2] = o["z0"][:, None]; v[:, 4:, 2] = o["z1"][:, None]
    t = TRI[None, :, :] + (8 * np.arange(n, dtype=np.uint32))[:, None, None]
    return v.reshape(-1, 3), t.reshape(-1, 3)


def subset(o, mask):
    return {k: v[mask] for k, v in o.items()}


def cast(o, origins, headings, grid, near, rmax, nthreads):
    """Cast the full beam grid from every pose against the boxes in `o`.

    Returns per-pose hit counts per object for 360 and 120 deg, and the first-hit
    distance per ray (P, n_el, n_az), which is inf where a beam hits nothing.
    """
    import open3d as o3d
    n, p = len(o["cx"]), len(origins)
    nr = grid.n_el * grid.n_az
    if n == 0:
        z = np.zeros((p, 0), dtype=np.int32)
        return z, z, np.full((p, grid.n_el, grid.n_az), np.inf, dtype=np.float32)
    scene = o3d.t.geometry.RaycastingScene(nthreads=nthreads)
    v, t = box_mesh(o)
    scene.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(t))
    rays = np.empty((p, nr, 6), dtype=np.float32)
    rays[:, :, :3] = np.asarray(origins, dtype=np.float32)[:, None, :]
    for i, h in enumerate(headings):
        rays[i, :, 3:] = grid.dirs(h)
    ans = scene.cast_rays(o3d.core.Tensor(rays.reshape(-1, 6)), nthreads=nthreads)
    t_hit = ans["t_hit"].numpy().reshape(p, grid.n_el, grid.n_az)
    prim = ans["primitive_ids"].numpy().reshape(p, grid.n_el, grid.n_az)
    rh = t_hit * grid.cos_el[None, :, None].astype(np.float32)
    ok = (prim != INVALID) & (rh > near) & (rh <= rmax)
    obj = (prim // 12).astype(np.int64)
    pose = np.broadcast_to(np.arange(p, dtype=np.int64)[:, None, None], prim.shape)
    c360 = np.bincount((pose * n + obj)[ok], minlength=p * n).reshape(p, n)
    ok120 = ok & grid.fov120[None, None, :]
    c120 = np.bincount((pose * n + obj)[ok120], minlength=p * n).reshape(p, n)
    return c360.astype(np.int32), c120.astype(np.int32), t_hit


def analytic_counts(grid, origin, heading, box, t_block, near, rmax):
    """Exact beam count on one box, optionally blocked by a first-hit distance map.

    Only the beams inside the box's angular window are tested with a slab
    intersection. Used for targets that do not block other beams (blocker set B)
    and as an independent check of the Open3D result.
    """
    cx, cy, dx, dy, yaw, z0, z1 = box
    c, s = math.cos(yaw), math.sin(yaw)
    rx, ry = origin[0] - cx, origin[1] - cy
    ox, oy = c * rx + s * ry, -s * rx + c * ry
    hx, hy = dx / 2.0, dy / 2.0
    r_near = math.hypot(max(abs(ox) - hx, 0.0), max(abs(oy) - hy, 0.0))
    corners = np.array([[cx + (lx * dx) * c - (ly * dy) * s, cy + (lx * dx) * s + (ly * dy) * c] for lx, ly in LOCAL])
    cdx, cdy = corners[:, 0] - origin[0], corners[:, 1] - origin[1]
    r_far = float(np.max(np.hypot(cdx, cdy)))
    if r_near < 1e-9:
        cols = np.arange(grid.n_az)
    else:
        centre = math.atan2(cy - origin[1], cx - origin[0])
        d = wrap(np.arctan2(cdy, cdx) - centre)
        base = wrap(centre - heading)
        j_lo = int(math.floor((base + float(d.min()) + math.pi) / grid.daz - 0.5)) - 1
        j_hi = int(math.ceil((base + float(d.max()) + math.pi) / grid.daz - 0.5)) + 1
        cols = np.arange(j_lo, j_hi + 1) % grid.n_az
        if cols.size >= grid.n_az:
            cols = np.arange(grid.n_az)
    zt, zb = z1 - origin[2], z0 - origin[2]
    el_hi = math.pi / 2 if (zt > 0 and r_near < 1e-9) else math.atan2(zt, r_near if zt > 0 else r_far)
    el_lo = -math.pi / 2 if (zb < 0 and r_near < 1e-9) else math.atan2(zb, r_near if zb < 0 else r_far)
    rows = np.nonzero((grid.el >= el_lo - 1e-9) & (grid.el <= el_hi + 1e-9))[0]
    if rows.size == 0:
        return 0, 0
    az = grid.az[cols] + heading - yaw
    ce, se = grid.cos_el[rows][:, None], grid.sin_el[rows][:, None]
    d3 = (ce * np.cos(az)[None, :], ce * np.sin(az)[None, :], np.broadcast_to(se, (rows.size, cols.size)))
    o3 = (ox, oy, origin[2] - (z0 + z1) / 2.0)
    h3 = (hx, hy, (z1 - z0) / 2.0)
    t_in = np.full((rows.size, cols.size), -np.inf)
    t_out = np.full((rows.size, cols.size), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for dd, oo, hh in zip(d3, o3, h3):
            t1, t2 = (-hh - oo) / dd, (hh - oo) / dd
            lo, hi = np.fmin(t1, t2), np.fmax(t1, t2)
            par = np.abs(dd) < 1e-15            # beam parallel to the slab
            lo = np.where(par, -np.inf if abs(oo) <= hh else np.inf, lo)
            hi = np.where(par, np.inf if abs(oo) <= hh else -np.inf, hi)
            t_in, t_out = np.maximum(t_in, lo), np.minimum(t_out, hi)
    hit = (t_out >= t_in) & (t_out > 0)
    t_first = np.where(t_in > 0, t_in, t_out)
    rh = t_first * ce
    ok = hit & (rh > near) & (rh <= rmax)
    if t_block is not None:
        ok &= t_first < t_block[np.ix_(rows, cols)]
    return int(ok.sum()), int(ok[:, grid.fov120[cols]].sum())


# ---------------------------------------------------------------------------
# Rule labels (the paper's own code, re-indexed to the input row order)
# ---------------------------------------------------------------------------

def sensor_xy(ex, ey, eh, cfg):
    return (ex + cfg.offset_x * math.cos(eh) - cfg.offset_y * math.sin(eh),
            ey + cfg.offset_x * math.sin(eh) + cfg.offset_y * math.cos(eh))


def rule_labels(g, ex, ey, eh, sensor_h, **sensor_kw):
    """Planar status and vertical-check visibility per object, for 120 and 360 deg.

    Status codes: 0 outside coverage, 1 inside coverage but planar-occluded, 2 planar-visible.
    `sensor_kw` overrides SensorConfig fields such as range_m or offset_x.
    """
    n = len(g)
    out = {}
    sx, sy = sensor_xy(ex, ey, eh, SensorConfig(**sensor_kw))
    rng = np.array([math.hypot(float(x) - sx, float(y) - sy) for x, y in zip(g["bbox_center_x"], g["bbox_center_y"])])
    order = np.argsort(rng, kind="stable")
    cls = g["class_name"].to_numpy()
    for fov in FOVS:
        res = classify_frame(g, ex, ey, eh, SensorConfig(fov_deg=float(fov), **sensor_kw))
        status = np.zeros(n, dtype=np.int8)
        vert = np.zeros(n, dtype=bool)
        for i, (c, st, h, ro, rt, ho) in enumerate(res):
            j = order[i]
            if rt != rng[j] or c != cls[j]:
                raise RuntimeError("rule output could not be aligned with the input rows")
            if st == "vis2d":
                status[j], vert[j] = 2, True
            elif st == "occ2d":
                status[j] = 1
                vert[j] = sensor_h + (h - sensor_h) * (ro / rt) >= ho
        out[fov] = (status, vert)
    return rng, out


def frame_objects(g):
    o = {"cx": g["bbox_center_x"].to_numpy(float), "cy": g["bbox_center_y"].to_numpy(float),
         "dx": g["bbox_dx"].to_numpy(float), "dy": g["bbox_dy"].to_numpy(float),
         "yaw": g["bbox_yaw"].to_numpy(float)}
    o["z0"] = np.zeros(len(g))
    o["z1"] = g["bbox_dz"].to_numpy(float)
    return o


def inside_vehicle(o, is_occ, sx, sy):
    """True if the sensor's plan position lies inside any car or truck footprint."""
    if not is_occ.any():
        return False
    c, s = np.cos(o["yaw"][is_occ]), np.sin(o["yaw"][is_occ])
    rx, ry = sx - o["cx"][is_occ], sy - o["cy"][is_occ]
    lx, ly = c * rx + s * ry, -s * rx + c * ry
    return bool(np.any((np.abs(lx) <= o["dx"][is_occ] / 2) & (np.abs(ly) <= o["dy"][is_occ] / 2)))


def raycast_counts(o, is_occ, origins, headings, grids, near, rmax, nthreads):
    """Counts for every beam table, blocker set and field of view: dict name -> (P, n) int32."""
    n, p = len(o["cx"]), len(origins)
    out = {}
    for key, grid in grids.items():
        a360, a120, _ = cast(o, origins, headings, grid, near, rmax, nthreads)
        out[f"{key}_A_360"], out[f"{key}_A_120"] = a360, a120
        if is_occ.all():
            out[f"{key}_B_360"], out[f"{key}_B_120"] = a360, a120
            continue
        b360 = np.zeros((p, n), dtype=np.int32)
        b120 = np.zeros((p, n), dtype=np.int32)
        v360, v120, t_veh = cast(subset(o, is_occ), origins, headings, grid, near, rmax, nthreads)
        b360[:, is_occ], b120[:, is_occ] = v360, v120
        for j in np.nonzero(~is_occ)[0]:
            box = (o["cx"][j], o["cy"][j], o["dx"][j], o["dy"][j], o["yaw"][j], o["z0"][j], o["z1"][j])
            for i in range(p):
                b360[i, j], b120[i, j] = analytic_counts(grid, origins[i], headings[i], box, t_veh[i], near, rmax)
        out[f"{key}_B_360"], out[f"{key}_B_120"] = b360, b120
    return out


def raycast_all(g, poses, cfg):
    """Ray-cast the recorded boxes of one frame from the given ego poses."""
    o = frame_objects(g)
    is_occ = np.isin(g["class_name"].to_numpy(), OCCLUDERS)
    origins = np.array([[*sensor_xy(ex, ey, eh, SensorConfig()), cfg["sensor_h"]] for ex, ey, eh in poses])
    headings = [eh for _, _, eh in poses]
    out = raycast_counts(o, is_occ, origins, headings, GRIDS, cfg["near"], cfg["rmax"], cfg["nthreads"])
    return out, origins, is_occ, o


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

GRIDS, CFG, EGOS = {}, {}, []


def _init(cfg):
    global GRIDS, CFG, EGOS
    CFG = cfg
    GRIDS = {k: RayGrid(k) for k in cfg["sensors"]}
    EGOS = [p for lane in DEFAULT_APPROACHES for p in lane.sample_positions()]


def scene_worker(task):
    """Fixed approach-grid poses on one frame; every reference road user is a target."""
    frame, g = task
    g = g.reset_index(drop=True)
    n = len(g)
    counts, origins, is_occ, o = raycast_all(g, EGOS, CFG)
    rows = []
    for i, (ex, ey, eh) in enumerate(EGOS):
        rng, lab = rule_labels(g, ex, ey, eh, CFG["sensor_h"])
        d = {"frame_idx": np.full(n, frame, dtype=np.int32), "pose": np.full(n, i, dtype=np.int16),
             "class_name": g["class_name"].to_numpy(), "range_m": rng.astype(np.float32),
             "sensor_in_vehicle": np.full(n, inside_vehicle(o, is_occ, origins[i, 0], origins[i, 1]))}
        for fov in FOVS:
            d[f"status_{fov}"], d[f"vertical_{fov}"] = lab[fov]
        for name, c in counts.items():
            d[name] = c[i]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def partner_worker(task):
    """Recorded vehicle egos on one frame; the target is the screened conflict partner."""
    frame, g, pairs = task
    rows = []
    for ego in sorted({e for e, _ in pairs}):
        if not (g["track_id"] == ego).any():
            continue
        er = g[g["track_id"] == ego].iloc[0]
        scene = g[g["track_id"] != ego].reset_index(drop=True)
        if scene.empty:
            continue
        ex, ey, eh = float(er.bbox_center_x), float(er.bbox_center_y), float(er.bbox_yaw)
        counts, origins, is_occ, o = raycast_all(scene, [(ex, ey, eh)], CFG)
        rng, lab = rule_labels(scene, ex, ey, eh, CFG["sensor_h"])
        tid = scene["track_id"].to_numpy()
        for partner in sorted({q for e, q in pairs if e == ego}):
            j = np.nonzero(tid == partner)[0]
            if j.size == 0:
                continue
            j = int(j[0])
            d = {"frame_idx": frame, "ego_tid": ego, "partner_tid": partner,
                 "class_name": scene["class_name"].iloc[j], "range_m": float(rng[j]),
                 "sensor_in_vehicle": inside_vehicle(o, is_occ, origins[0, 0], origins[0, 1])}
            for fov in FOVS:
                d[f"status_{fov}"], d[f"vertical_{fov}"] = int(lab[fov][0][j]), bool(lab[fov][1][j])
            for name, c in counts.items():
                d[name] = int(c[0, j])
            rows.append(d)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def confusion(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    n = pred.size
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum()); tn = n - tp - fp - fn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    div = lambda a, b: (a / b) if b else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "specificity": div(tn, tn + fp), "agreement": po, "kappa": div(po - pe, 1 - pe)}


def summarize(df, sensors, unit_cols=None):
    """Pooled rates and rule-versus-ray-cast agreement; optional mean of per-unit fractions."""
    out = {"n": int(len(df))}
    for fov in FOVS:
        planar = (df[f"status_{fov}"] == 2).to_numpy()
        vert = df[f"vertical_{fov}"].to_numpy()
        block = {"planar_rule": float(planar.mean()), "vertical_check": float(vert.mean()), "raycast": {}}
        if unit_cols:
            keys = [df[c] for c in unit_cols]
            block["unit_mean"] = {"planar_rule": float(pd.Series(planar).groupby([k.to_numpy() for k in keys]).mean().mean()),
                                  "vertical_check": float(pd.Series(vert).groupby([k.to_numpy() for k in keys]).mean().mean())}
        for s in sensors:
            for variant in "AB":
                c = df[f"{s}_{variant}_{fov}"].to_numpy()
                for k in THRESHOLDS:
                    truth = c >= k
                    e = {"observability": float(truth.mean()),
                         "planar_rule_vs_raycast": confusion(planar, truth),
                         "vertical_check_vs_raycast": confusion(vert, truth)}
                    if unit_cols:
                        e["unit_mean_observability"] = float(
                            pd.Series(truth).groupby([k_.to_numpy() for k_ in keys]).mean().mean())
                    block["raycast"][f"{s}|{variant}|k>={k}"] = e
        out[str(fov)] = block
    return out


def block_intervals(df, unit, length, block, sensors, reps=2000, seed=20261128):
    """95% percentile intervals from a circular moving-block bootstrap over time units.

    `unit` is each row's position on a circular time axis of `length` units; blocks of
    `block` consecutive units are resampled, as for the intervals in the paper.
    """
    rs = np.random.default_rng(seed)
    starts = rs.integers(0, length, size=(reps, math.ceil(length / block)))

    def window_sums(a):
        c = np.concatenate([[0.0], np.cumsum(np.concatenate([a, a[:block]]))])
        return (c[starts + block] - c[starts]).sum(axis=1)

    den = window_sums(np.bincount(unit, minlength=length).astype(float))
    cols = {}
    for fov in FOVS:
        cols[f"planar_rule|{fov}"] = (df[f"status_{fov}"] == 2).to_numpy(float)
        cols[f"vertical_check|{fov}"] = df[f"vertical_{fov}"].to_numpy(float)
        for s_ in sensors:
            for variant in "AB":
                cols[f"raycast|{s_}|{variant}|k>=5|{fov}"] = (df[f"{s_}_{variant}_{fov}"].to_numpy() >= 5).astype(float)
    out = {"method": f"circular moving-block bootstrap, block {block} of {length} time units, {reps} replicates"}
    for name, x in cols.items():
        r = window_sums(np.bincount(unit, weights=x, minlength=length)) / den
        lo, hi = np.percentile(r, [2.5, 97.5])
        out[name] = {"observability": float(x.mean()), "ci95": [float(lo), float(hi)],
                     "remaining_for_infrastructure": float(1 - x.mean()), "remaining_ci95": [float(1 - hi), float(1 - lo)]}
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def self_test():
    """Open3D counts must match the independent slab test, and the documented cases must hold."""
    cfg = {"sensors": ["os1_128", "vlp_16"], "sensor_h": 1.8, "near": 1.5, "rmax": 35.0, "nthreads": 2}
    _init(cfg)
    rs = np.random.default_rng(7)
    worst, total = 0, 0
    for _ in range(200):
        n = int(rs.integers(1, 6))
        o = {"cx": rs.uniform(-30, 30, n), "cy": rs.uniform(-30, 30, n), "dx": rs.uniform(0.5, 6, n),
             "dy": rs.uniform(0.5, 2.5, n), "yaw": rs.uniform(-math.pi, math.pi, n),
             "z0": np.zeros(n), "z1": rs.uniform(1.0, 3.2, n)}
        origin = np.array([rs.uniform(-5, 5), rs.uniform(-5, 5), 1.8])
        heading = float(rs.uniform(-math.pi, math.pi))
        for grid in GRIDS.values():
            for j in range(n):                       # one box at a time: no occlusion, counts must agree
                one = subset(o, np.arange(n) == j)
                c360, c120, _ = cast(one, origin[None], [heading], grid, 1.5, 35.0, 2)
                box = (o["cx"][j], o["cy"][j], o["dx"][j], o["dy"][j], o["yaw"][j], 0.0, o["z1"][j])
                a360, a120 = analytic_counts(grid, origin, heading, box, None, 1.5, 35.0)
                worst = max(worst, abs(int(c360[0, 0]) - a360), abs(int(c120[0, 0]) - a120))
                total += a360
    assert total > 10000 and worst <= 2, (total, worst)

    grid = GRIDS["os1_128"]
    wall = {"cx": np.array([10.0]), "cy": np.array([0.0]), "dx": np.array([2.0]), "dy": np.array([6.0]),
            "yaw": np.array([0.0]), "z0": np.zeros(1), "z1": np.array([1.5])}
    origin = np.array([[0.0, 0.0, 1.8]])
    _, _, t_wall = cast(wall, origin, [0.0], grid, 1.5, 35.0, 2)
    short = (20.0, 0.0, 0.6, 0.6, 0.0, 0.0, 1.2)     # fully hidden behind the 1.5 m blocker
    tall = (20.0, 0.0, 0.6, 0.6, 0.0, 0.0, 3.0)      # its top clears the blocker
    assert analytic_counts(grid, origin[0], 0.0, short, t_wall[0], 1.5, 35.0)[0] == 0
    assert analytic_counts(grid, origin[0], 0.0, short, None, 1.5, 35.0)[0] > 0
    assert analytic_counts(grid, origin[0], 0.0, tall, t_wall[0], 1.5, 35.0)[0] > 0
    behind = (-10.0, 0.0, 0.6, 0.6, 0.0, 0.0, 1.7)   # behind the ego: seen at 360 deg only
    c360, c120 = analytic_counts(grid, origin[0], 0.0, behind, None, 1.5, 35.0)
    assert c360 > 0 and c120 == 0
    far = (40.0, 0.0, 0.6, 0.6, 0.0, 0.0, 1.7)       # beyond the 35 m range
    assert analytic_counts(grid, origin[0], 0.0, far, None, 1.5, 35.0)[0] == 0
    print(f"self-test passed: {total} analytic returns compared, largest per-box count difference {worst}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tracks", type=Path)
    ap.add_argument("--candidates", type=Path, help="screened candidate table; enables the conflict-partner run")
    ap.add_argument("--out-dir", type=Path, help="aggregate JSON is written here")
    ap.add_argument("--private-dir", type=Path, help="row-level tables are written here; keep private")
    ap.add_argument("--n-frames", type=int, default=800, help="evenly spaced frames for the scene-wide run")
    ap.add_argument("--sensors", nargs="+", default=list(BEAMS), choices=list(BEAMS))
    ap.add_argument("--sensor-h", type=float, default=1.8)
    ap.add_argument("--range-m", type=float, default=35.0)
    ap.add_argument("--near-blind-m", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--skip-scene", action="store_true")
    ap.add_argument("--summarize-only", action="store_true",
                    help="rebuild the JSON from the row tables already in --private-dir, without casting")
    ap.add_argument("--max-partner-frames", type=int, default=0, help="debug: limit candidate frames")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not (a.tracks and a.out_dir and a.private_dir):
        ap.error("--tracks, --out-dir and --private-dir are required")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.private_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"sensors": a.sensors, "sensor_h": a.sensor_h, "near": a.near_blind_m, "rmax": a.range_m,
           "nthreads": a.threads_per_worker}
    cols = ["frame_idx", "track_id", "class_name", "bbox_center_x", "bbox_center_y",
            "bbox_dx", "bbox_dy", "bbox_dz", "bbox_yaw"]
    tracks = pd.read_parquet(a.tracks, columns=cols)
    tracks["class_name"] = tracks["class_name"].str.lower().str.replace("bike", "bicycle")
    frames = np.sort(tracks["frame_idx"].unique())
    import open3d as o3d
    result = {"description": "Beam-level ray casting versus the PACO planar rule and vertical check. "
                             "Model-to-model comparison on recorded boxes; not a measured onboard point cloud.",
              "provenance": {"tracks_sha256": sha256(a.tracks), "script_sha256": sha256(Path(__file__)),
                             "open3d": o3d.__version__, "numpy": np.__version__, "pandas": pd.__version__},
              "settings": {"sensor_height_m": a.sensor_h, "range_m": a.range_m, "near_blind_m": a.near_blind_m,
                           "forward_offset_m": SensorConfig().offset_x, "ground": "flat; box spans 0..bbox_dz",
                           "thresholds": list(THRESHOLDS), "blocker_sets": {"A": "all recorded boxes", "B": "cars and trucks only"},
                           "beam_tables": {k: BEAMS[k]["label"] for k in a.sensors}}}
    df = pf = None
    scene_path, partner_path = a.private_dir / "raycast_scene_rows.parquet", a.private_dir / "raycast_partner_rows.parquet"
    if a.summarize_only:
        df = pd.read_parquet(scene_path) if scene_path.exists() else None
        pf = pd.read_parquet(partner_path) if partner_path.exists() else None
        result["provenance"]["note"] = "summary rebuilt from stored row tables"
    else:
        with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
            if not a.skip_scene:
                sample = frames[np.linspace(0, len(frames) - 1, min(a.n_frames, len(frames))).astype(int)]
                tasks = [(int(f), g) for f, g in tracks[tracks["frame_idx"].isin(sample)].groupby("frame_idx")]
                t0 = time.time()
                df = pd.concat(pool.imap_unordered(scene_worker, tasks, chunksize=2), ignore_index=True)
                df = df.sort_values(["frame_idx", "pose"], kind="stable").reset_index(drop=True)
                df.to_parquet(scene_path)
                print(f"scene-wide: {len(tasks)} frames, {len(df)} rows, {time.time() - t0:.0f} s", flush=True)
            if a.candidates:
                cand = pd.read_parquet(a.candidates)
                for c in ("class_a", "class_b"):
                    cand[c] = cand[c].str.lower().str.replace("bike", "bicycle")
                by_frame = {}
                for r in cand.itertuples(index=False):
                    lst = by_frame.setdefault(int(r.frame_idx), [])
                    if r.class_a in EGO_CLASSES:
                        lst.append((int(r.track_id_a), int(r.track_id_b)))
                    if r.class_b in EGO_CLASSES:
                        lst.append((int(r.track_id_b), int(r.track_id_a)))
                wanted = sorted(f for f, v in by_frame.items() if v)
                if a.max_partner_frames:
                    wanted = wanted[:a.max_partner_frames]
                groups = {int(f): g for f, g in tracks[tracks["frame_idx"].isin(wanted)].groupby("frame_idx")}
                tasks = [(f, groups[f], by_frame[f]) for f in wanted if f in groups]
                t0 = time.time()
                pf = pd.concat(pool.imap_unordered(partner_worker, tasks, chunksize=16), ignore_index=True)
                pf = pf.sort_values(["frame_idx", "ego_tid", "partner_tid"], kind="stable").reset_index(drop=True)
                pf.to_parquet(partner_path)
                print(f"conflict partner: {len(tasks)} frames, {len(pf)} rows, {time.time() - t0:.0f} s", flush=True)
    if df is not None:
        sampled = np.sort(df["frame_idx"].unique())
        spacing_s = float(np.median(np.diff(sampled))) / 10.0 if len(sampled) > 1 else 0.0
        block = max(1, round(120.0 / spacing_s)) if spacing_s else 1
        clear = df[~df["sensor_in_vehicle"]]
        result["scene_wide"] = {
            "cohort": f"{len(sampled)} evenly spaced frames x 60 approach-grid poses; pooled over road users",
            "all": summarize(df, a.sensors, ["frame_idx", "pose"]),
            "intervals_95": block_intervals(df, np.searchsorted(sampled, df["frame_idx"].to_numpy()),
                                            len(sampled), min(block, len(sampled)), a.sensors),
            "sensor_not_inside_vehicle_footprint": summarize(clear, a.sensors, ["frame_idx", "pose"]),
            "by_class": {c: summarize(df[df["class_name"] == c], a.sensors) for c in CLASSES}}
    if pf is not None:
        if a.candidates:
            result["provenance"]["candidates_sha256"] = sha256(a.candidates)
        f0 = int(frames[0])
        result["ego_conflict_partner"] = {
            "cohort": "ordered ego-partner frames from the screened candidates; ego excluded from targets and blockers",
            "all": summarize(pf, a.sensors),
            "intervals_95": block_intervals(pf, pf["frame_idx"].to_numpy() - f0, int(frames[-1]) - f0 + 1, 1200, a.sensors),
            "by_partner_class": {c: summarize(pf[pf["class_name"] == c], a.sensors)
                                 for c in CLASSES if (pf["class_name"] == c).any()}}
    (a.out_dir / "raycast_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", a.out_dir / "raycast_validation.json")


if __name__ == "__main__":
    main()
