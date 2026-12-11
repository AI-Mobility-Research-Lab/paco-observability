#!/usr/bin/env python3
"""Check the PACO visibility rules against measured onboard LiDAR in public V2X datasets.

For every frame of a real instrumented vehicle, the reference road users are the
dataset's cooperative 3D boxes. A box counts as measured-visible from the vehicle
when at least k of the vehicle's own LiDAR returns fall inside it. The same boxes
are then passed to
  - the paper's planar angular-shadow rule,
  - the paper's vertical line-of-sight check, and
  - the beam-level ray-cast model (compute_raycast_visibility.py),
and each prediction is scored against the measurement (precision, recall, kappa).

Because the datasets also carry roadside LiDAR, infrastructure coverage is
measured in the same way instead of being assumed complete, so the attribution
can be repeated with a non-empty "missed by all views" set.

Supported layouts:
  v2x-seq-spd   DAIR-V2X sequential perception dataset (vehicle-side, infrastructure-side, cooperative)
  v2x-real      V2X-Real in OPV2V layout (<split>/<scenario>/<agent>/<timestamp>.bin + .yaml)

Limits that the output repeats: reference boxes exist only where some agent's
annotators saw an object, so the reference is an upper-bounded set and not ground
truth for the scene; vehicle and roadside clouds are not exactly simultaneous;
the rule and the ray cast see only labelled boxes, with no buildings, vegetation
or unlabelled objects; beam tables are evenly spaced approximations.

Dataset files are read as data only. Row-level output stays in the private
directory; the JSON summary holds aggregates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_raycast_visibility as rc  # noqa: E402

CLASSES = rc.CLASSES
THRESHOLDS = (1, 5, 10)
RANGE_CAPS = (35.0, 50.0, 75.0)
RANGE_BINS = (1.5, 15.0, 35.0, 50.0, 75.0, 100.0)
SCENE_RADIUS = 50.0          # reference scene: boxes within this distance of a roadside unit
BOX_MARGIN_XY = 0.10         # m added to the footprint when counting returns
BOX_FLOOR_SKIP = 0.20        # m skipped above the box bottom so ground returns are not counted
BOX_MARGIN_TOP = 0.10

DAIR_CLASS = {"car": "car", "van": "car", "truck": "truck", "bus": "truck", "pedestrian": "pedestrian",
              "cyclist": "bicycle", "motorcyclist": "bicycle", "tricyclist": "bicycle", "barrowlist": "bicycle"}
V2XREAL_CLASS = {"car": "car", "policecar": "car", "van": "car",
                 "truck": "truck", "longvehicle": "truck", "concretetruck": "truck", "bus": "truck",
                 "pedestrian": "pedestrian", "child": "pedestrian", "roadworker": "pedestrian",
                 "scooter": "bicycle", "scooterrider": "bicycle", "motorcycle": "bicycle",
                 "motorcylerider": "bicycle", "motorcyclerider": "bicycle", "bicyclerider": "bicycle"}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def pose_matrix(x, y, z, roll, yaw, pitch):
    """OPV2V / CARLA convention: pose [x, y, z, roll, yaw, pitch] in metres and degrees -> 4x4."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    m = np.identity(4)
    m[:3, 3] = (x, y, z)
    m[0, :3] = (cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr)
    m[1, :3] = (sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr)
    m[2, :3] = (sp, -cp * sr, cp * cr)
    return m


def rt(rotation, translation):
    m = np.identity(4)
    m[:3, :3] = np.asarray(rotation, float)
    m[:3, 3] = np.asarray(translation, float).reshape(3)
    return m


def apply(m, pts):
    return pts @ m[:3, :3].T + m[:3, 3]


def count_in_box(pts, az_ok, b):
    """Returns inside one box (all, and those inside the 120 deg forward sector).

    The test runs in the box's own frame, so boxes labelled in another agent's
    slightly tilted sensor frame are handled exactly.
    """
    d = pts - b["c"]
    near = (np.abs(d[:, 0]) < b["rad"]) & (np.abs(d[:, 1]) < b["rad"])
    if not near.any():
        return 0, 0
    loc = d[near] @ b["R"]
    h = b["h"]
    inside = ((np.abs(loc[:, 0]) <= h[0] + BOX_MARGIN_XY) & (np.abs(loc[:, 1]) <= h[1] + BOX_MARGIN_XY)
              & (loc[:, 2] >= -h[2] + BOX_FLOOR_SKIP) & (loc[:, 2] <= h[2] + BOX_MARGIN_TOP))
    return int(inside.sum()), (int((inside & az_ok[near]).sum()) if az_ok is not None else 0)


def yaw_rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def sensor_height(pts, seed=0):
    """Distance from the LiDAR origin to the road plane fitted to nearby low returns.

    A plane is fitted (RANSAC, 0.10 m tolerance, then least squares on the inliers) to
    returns 3-20 m away in the lower part of the cloud, so a sensor frame that is tilted
    against the road does not bias the height.
    """
    r = np.hypot(pts[:, 0], pts[:, 1])
    q = pts[(r > 3) & (r < 20) & (pts[:, 2] < 0) & (pts[:, 2] > -6)]
    if len(q) < 300:
        return float("nan")
    rs = np.random.default_rng(seed)
    if len(q) > 12000:
        q = q[rs.choice(len(q), 12000, replace=False)]
    allq = q
    q = q[q[:, 2] <= np.percentile(q[:, 2], 60)]
    best, best_n = None, -1
    for _ in range(300):
        a, b_, c = q[rs.choice(len(q), 3, replace=False)]
        nrm = np.cross(b_ - a, c - a)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9 or abs(nrm[2]) / ln < 0.9:          # the road is within ~25 deg of the sensor's xy plane
            continue
        nrm = nrm / ln * np.sign(nrm[2])
        # The road is the lowest surface: skip planes (kerbs, walls, raised ground) that leave
        # more than 5% of the nearby returns over 0.30 m beneath them.
        if (((allq - a) @ nrm) < -0.30).mean() > 0.05:
            continue
        inl = np.abs((q - a) @ nrm) < 0.10
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None or best_n < 100:
        return float("nan")
    g = q[best]
    coef, *_ = np.linalg.lstsq(np.c_[g[:, 0], g[:, 1], np.ones(len(g))], g[:, 2], rcond=None)
    return float(abs(coef[2]) / math.sqrt(coef[0] ** 2 + coef[1] ** 2 + 1.0))


# ---------------------------------------------------------------------------
# Dataset adapters: each frame is (meta, ego points, boxes, [roadside points], [roadside origins])
# all expressed in the ego LiDAR frame (x forward, z up).
# ---------------------------------------------------------------------------

class SeqSPD:
    name = "v2x-seq-spd"
    beam_key = "uniform_40"

    def __init__(self, root, delta="auto"):
        self.root = Path(root)
        self.pairs = json.loads((self.root / "cooperative/data_info.json").read_text())
        self.delta_mode = delta
        if delta == "auto":
            self.delta_mode, self.delta_scores = self._pick_delta()

    def __len__(self):
        return len(self.pairs)

    def _read_pcd(self, path):
        import open3d as o3d
        p = np.asarray(o3d.io.read_point_cloud(str(path)).points)
        return p[np.isfinite(p).all(axis=1)]

    def _transforms(self, pair):
        v, i = pair["vehicle_frame"], pair["infrastructure_frame"]
        j = lambda p: json.loads((self.root / p).read_text())
        l2n = j(f"vehicle-side/calib/lidar_to_novatel/{v}.json")["transform"]
        n2w = j(f"vehicle-side/calib/novatel_to_world/{v}.json")
        i2w = j(f"infrastructure-side/calib/virtuallidar_to_world/{i}.json")
        ego_to_world = rt(n2w["rotation"], n2w["translation"]) @ rt(l2n["rotation"], l2n["translation"])
        return ego_to_world, rt(i2w["rotation"], i2w["translation"])

    def _infra_to_ego(self, pair, mode):
        ego_to_world, inf_to_world = self._transforms(pair)
        off = pair.get("system_error_offset") or {}
        sign = {"none": 0.0, "plus": 1.0, "minus": -1.0}[mode]
        shift = np.identity(4)
        shift[:2, 3] = (sign * float(off.get("delta_x", 0.0)), sign * float(off.get("delta_y", 0.0)))
        return np.linalg.inv(ego_to_world) @ shift @ inf_to_world

    def _boxes(self, pair):
        rows = []
        for o in json.loads((self.root / f"cooperative/label/{pair['vehicle_frame']}.json").read_text()):
            cls = DAIR_CLASS.get(str(o["type"]).lower())
            if cls is None:
                continue
            d, c = o["3d_dimensions"], o["3d_location"]
            rows.append({"cls": cls, "src": o.get("from_side", ""), "cx": float(c["x"]), "cy": float(c["y"]),
                         "cz": float(c["z"]), "dx": float(d["l"]), "dy": float(d["w"]), "dz": float(d["h"]),
                         "yaw": float(o["rotation"]), "R": yaw_rotation(float(o["rotation"]))})
        return pd.DataFrame(rows)

    def _pick_delta(self):
        """Choose how the published system_error_offset enters the roadside-to-vehicle transform:
        the option that puts most roadside returns inside roadside-labelled boxes."""
        scores = {}
        idx = np.linspace(0, len(self.pairs) - 1, min(20, len(self.pairs))).astype(int)
        for mode in ("none", "plus", "minus"):
            total = 0
            for k in idx:
                pair = self.pairs[k]
                boxes = self._boxes(pair)
                boxes = boxes[boxes["src"] == "inf"]
                pts = apply(self._infra_to_ego(pair, mode),
                            self._read_pcd(self.root / f"infrastructure-side/velodyne/{pair['infrastructure_frame']}.pcd"))
                for b in box_records(boxes):
                    total += count_in_box(pts, None, b)[0]
            scores[mode] = total
        return max(scores, key=scores.get), scores

    def frame(self, k):
        pair = self.pairs[k]
        v, i = pair["vehicle_frame"], pair["infrastructure_frame"]
        m = self._infra_to_ego(pair, self.delta_mode)
        meta = {"scenario": pair.get("vehicle_sequence", ""), "frame": v, "ego": "vehicle"}
        return (meta, self._read_pcd(self.root / f"vehicle-side/velodyne/{v}.pcd"), self._boxes(pair),
                [apply(m, self._read_pcd(self.root / f"infrastructure-side/velodyne/{i}.pcd"))], [m[:3, 3]])


def _yaml_load(path):
    import yaml
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

    class Loader(loader):
        pass
    Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(
        r"^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?|[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)"
        r"|\.[0-9_]+(?:[eE][-+][0-9]+)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"), list("-+0123456789."))
    with open(path) as f:
        return yaml.load(f, Loader=Loader)


class V2XReal:
    name = "v2x-real"
    beam_key = "uniform_128"

    def __init__(self, root, max_scenarios=0):
        self.root = Path(root)
        self.index = []
        scenarios = sorted(p for p in self.root.iterdir() if p.is_dir())
        self.skipped_no_infra = 0
        kept = 0
        for sc in scenarios:
            agents = sorted((p.name for p in sc.iterdir() if p.is_dir() and re.fullmatch(r"-?\d+", p.name)), key=int)
            infra = [a for a in agents if int(a) < 0]
            if not infra:
                self.skipped_no_infra += 1
                continue
            kept += 1
            if max_scenarios and kept > max_scenarios:
                break
            for ego in (a for a in agents if int(a) >= 0):
                for y in sorted((sc / ego).glob("*.yaml")):
                    if (sc / ego / (y.stem + ".bin")).exists():
                        self.index.append((sc, ego, y.stem, tuple(agents)))

    def __len__(self):
        return len(self.index)

    @staticmethod
    def _points(path):
        p = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        return p[np.isfinite(p).all(axis=1)]

    def frame(self, k):
        sc, ego, ts, agents = self.index[k]
        ego_meta = _yaml_load(sc / ego / f"{ts}.yaml")
        world_to_ego = np.linalg.inv(pose_matrix(*ego_meta["lidar_pose"]))
        objects, infra_pts, infra_org = {}, [], []
        for a in agents:
            y = sc / a / f"{ts}.yaml"
            if not y.exists():
                continue
            meta = ego_meta if a == ego else _yaml_load(y)
            tag = "self" if a == ego else ("inf" if int(a) < 0 else "veh")
            for oid, o in (meta.get("vehicles") or {}).items():
                rec = objects.setdefault(oid, {"o": o, "src": set()})
                rec["src"].add(tag)
                if tag == "self":
                    rec["o"] = o
            if int(a) < 0 and (sc / a / f"{ts}.bin").exists():
                m = world_to_ego @ pose_matrix(*meta["lidar_pose"])
                infra_pts.append(apply(m, self._points(sc / a / f"{ts}.bin")))
                infra_org.append(m[:3, 3])
        rows = []
        for rec in objects.values():
            o = rec["o"]
            cls = V2XREAL_CLASS.get(str(o.get("obj_type", "")).lower())
            if cls is None:
                continue
            loc, cen, ang, ext = o["location"], o.get("center", [0, 0, 0]), o["angle"], o["extent"]
            m = world_to_ego @ pose_matrix(loc[0] + cen[0], loc[1] + cen[1], loc[2] + cen[2], ang[0], ang[1], ang[2])
            rows.append({"cls": cls, "src": "+".join(sorted(rec["src"])), "cx": m[0, 3], "cy": m[1, 3], "cz": m[2, 3],
                         "dx": 2 * float(ext[0]), "dy": 2 * float(ext[1]), "dz": 2 * float(ext[2]),
                         "yaw": math.atan2(m[1, 0], m[0, 0]), "R": m[:3, :3]})
        meta = {"scenario": sc.name, "frame": ts, "ego": ego}
        return meta, self._points(sc / ego / f"{ts}.bin"), pd.DataFrame(rows), infra_pts, infra_org


# ---------------------------------------------------------------------------
# Per-frame evaluation
# ---------------------------------------------------------------------------

def box_records(boxes):
    out = []
    for r in boxes.itertuples(index=False):
        out.append({"c": np.array([r.cx, r.cy, r.cz]), "R": np.asarray(r.R, float),
                    "h": np.array([r.dx, r.dy, r.dz]) / 2.0, "rad": math.hypot(r.dx, r.dy) / 2 + BOX_MARGIN_XY + 0.3})
    return out


DATA, GRID, NTHREADS = None, None, 2


def _init(kind, root, opts, nthreads):
    global DATA, GRID, NTHREADS
    DATA = make_dataset(kind, root, opts)
    GRID = {DATA.beam_key: rc.RayGrid(DATA.beam_key)}
    NTHREADS = nthreads


def make_dataset(kind, root, opts):
    if kind == "v2x-seq-spd":
        return SeqSPD(root, delta=opts.get("delta", "auto"))
    return V2XReal(root, max_scenarios=opts.get("max_scenarios", 0))


def evaluate(k):
    meta, pts, boxes, infra_pts, infra_org = DATA.frame(k)
    if boxes.empty:
        return None
    # The ego itself may be labelled by another agent: drop boxes that contain the sensor.
    c, s = np.cos(boxes["yaw"].to_numpy()), np.sin(boxes["yaw"].to_numpy())
    lx = -(c * boxes["cx"].to_numpy() + s * boxes["cy"].to_numpy())
    ly = -(-s * boxes["cx"].to_numpy() + c * boxes["cy"].to_numpy())
    own = (np.abs(lx) <= boxes["dx"].to_numpy() / 2 + 0.5) & (np.abs(ly) <= boxes["dy"].to_numpy() / 2 + 0.5)
    boxes = boxes[~own].reset_index(drop=True)
    if boxes.empty:
        return None
    hs = sensor_height(pts)
    if not math.isfinite(hs):
        return None
    n = len(boxes)
    az_ok = np.abs(np.arctan2(pts[:, 1], pts[:, 0])) <= math.radians(60.0)
    recs = box_records(boxes)
    n_ego, n_ego120, n_inf = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    for j, b in enumerate(recs):
        n_ego[j], n_ego120[j] = count_in_box(pts, az_ok, b)
        n_inf[j] = sum(count_in_box(p, None, b)[0] for p in infra_pts)
    # Paper rules on the same boxes: sensor at the LiDAR origin, no range cap (cohorts apply it later).
    # As in the paper, the vertical check takes each box's own height above a common road plane.
    g = pd.DataFrame({"class_name": boxes["cls"], "bbox_center_x": boxes["cx"], "bbox_center_y": boxes["cy"],
                      "bbox_dx": boxes["dx"], "bbox_dy": boxes["dy"], "bbox_dz": boxes["dz"], "bbox_yaw": boxes["yaw"]})
    rng, lab = rc.rule_labels(g, 0.0, 0.0, 0.0, hs, range_m=1.0e4, offset_x=0.0)
    o = {"cx": boxes["cx"].to_numpy(float), "cy": boxes["cy"].to_numpy(float), "dx": boxes["dx"].to_numpy(float),
         "dy": boxes["dy"].to_numpy(float), "yaw": boxes["yaw"].to_numpy(float),
         "z0": (boxes["cz"] - boxes["dz"] / 2).to_numpy(float), "z1": (boxes["cz"] + boxes["dz"] / 2).to_numpy(float)}
    is_occ = np.isin(boxes["cls"].to_numpy(), rc.OCCLUDERS)
    counts = rc.raycast_counts(o, is_occ, np.zeros((1, 3)), [0.0], GRID, 1.5, 1.0e4, NTHREADS)
    key = DATA.beam_key
    d_inf = np.full(n, np.inf)
    for org in infra_org:
        d_inf = np.minimum(d_inf, np.hypot(o["cx"] - org[0], o["cy"] - org[1]))
    return pd.DataFrame({
        "scenario": meta["scenario"], "frame": meta["frame"], "ego": meta["ego"], "sensor_h": hs,
        "cls": boxes["cls"].to_numpy(), "src": boxes["src"].to_numpy(), "range_m": rng,
        "in_fov120": lab[120][0] != 0, "in_near_blind": lab[360][0] == 0,
        "planar": lab[360][0] == 2, "vertical": lab[360][1],
        "n_ego": n_ego, "n_ego120": n_ego120, "n_inf": n_inf, "d_infra": d_inf,
        "rc_A_360": counts[f"{key}_A_360"][0], "rc_A_120": counts[f"{key}_A_120"][0],
        "rc_B_360": counts[f"{key}_B_360"][0], "rc_B_120": counts[f"{key}_B_120"][0]})


def safe_evaluate(k):
    """A frame with a missing or unreadable file is skipped and counted, not fatal."""
    try:
        return evaluate(k)
    except Exception as exc:                      # noqa: BLE001 - incomplete archives are a known dataset issue
        return f"{type(exc).__name__}: {exc}"[:200]


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def rule_scores(d, fov, k):
    meas = (d["n_ego120"] if fov == 120 else d["n_ego"]).to_numpy() >= k
    out = {"n": int(len(d)), "measured_visible": float(meas.mean()) if len(d) else None}
    if not len(d):
        return out
    preds = {"planar_rule": d["planar"].to_numpy(), "vertical_check": d["vertical"].to_numpy(),
             "raycast_all_blockers": d[f"rc_A_{fov}"].to_numpy() >= k,
             "raycast_vehicle_blockers": d[f"rc_B_{fov}"].to_numpy() >= k}
    for name, p in preds.items():
        out[name] = {"predicted_visible": float(p.mean()), **rc.confusion(p, meas)}
    return out


def attribution(d, k, cap):
    """Four-way split of the reference scene, measured and as the paper's rule would report it."""
    if not len(d):
        return None
    in_range = (d["range_m"] <= cap).to_numpy() & ~d["in_near_blind"].to_numpy()
    fov = d["in_fov120"].to_numpy()
    inf = d["n_inf"].to_numpy() >= k
    out = {"n": int(len(d)), "onboard_range_cap_m": cap, "infrastructure_measured_coverage": float(inf.mean())}
    views = {"measured": ((d["n_ego120"].to_numpy() >= k) & fov & in_range, (d["n_ego"].to_numpy() >= k) & in_range, inf),
             "planar_rule_with_measured_infrastructure": (d["planar"].to_numpy() & fov & in_range,
                                                          d["planar"].to_numpy() & in_range, inf),
             "planar_rule_infrastructure_assumed_complete": (d["planar"].to_numpy() & fov & in_range,
                                                             d["planar"].to_numpy() & in_range, np.ones(len(d), bool))}
    for name, (b, u, i) in views.items():
        u = u | b
        out[name] = {"baseline_120": float(b.mean()), "onboard_gain_360": float((u & ~b).mean()),
                     "infrastructure_complementary": float((i & ~u).mean()), "missed_by_all": float((~i & ~u).mean())}
    return out


def label_cohorts(d):
    ego, road = d["src"].str.contains("self").to_numpy(), d["src"].str.contains("inf").to_numpy()
    return {"roadside_labelled": road, "labelled_for_ego": ego, "not_labelled_for_ego": ~ego,
            "roadside_labelled_not_for_ego": road & ~ego}


def summarize(df):
    out = {"n_boxes": int(len(df)), "n_frames": int(df.groupby(["scenario", "frame", "ego"]).ngroups),
           "n_scenarios": int(df["scenario"].nunique()),
           "sensor_height_m": {"median": float(df["sensor_h"].median()), "p05": float(df["sensor_h"].quantile(0.05)),
                               "p95": float(df["sensor_h"].quantile(0.95))},
           "boxes_by_class": {c: int((df["cls"] == c).sum()) for c in CLASSES},
           "boxes_by_label_source": {str(k): int(v) for k, v in df["src"].value_counts().items()}}
    usable = df[~df["in_near_blind"]]
    # Checks of the coordinate transforms: a box an agent labelled itself should hold that agent's returns.
    own, road = usable[usable["src"].str.contains("self")], df[df["src"].str.contains("inf")]
    out["alignment_checks"] = {
        "self_labelled_boxes": int(len(own)), "self_labelled_with_5_or_more_ego_returns": float((own["n_ego"] >= 5).mean()),
        "roadside_labelled_boxes": int(len(road)),
        "roadside_labelled_with_more_than_5_roadside_returns": float((road["n_inf"] > 5).mean())}
    val = {}
    for fov in (120, 360):
        cohort = usable[usable["in_fov120"]] if fov == 120 else usable
        for cap in RANGE_CAPS:
            d = cohort[cohort["range_m"] <= cap]
            for k in THRESHOLDS:
                e = rule_scores(d, fov, k)
                if k == 5:
                    e["by_class"] = {c: rule_scores(d[d["cls"] == c], fov, k) for c in CLASSES}
                val[f"fov{fov}|range<={cap:g}|k>={k}"] = e
    out["rule_versus_measured"] = val
    # Who labelled a box matters: boxes labelled from the ego vehicle's own cloud are visible by construction,
    # whereas boxes labelled from a roadside unit do not depend on what the ego vehicle saw.
    by_src = {}
    for name, mask in label_cohorts(usable).items():
        for cap in RANGE_CAPS:
            by_src[f"{name}|fov360|range<={cap:g}|k>=5"] = rule_scores(usable[mask & (usable["range_m"] <= cap)], 360, 5)
    out["rule_versus_measured_by_label_source"] = by_src
    bins = {}
    for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:]):
        d = usable[(usable["range_m"] > lo) & (usable["range_m"] <= hi)]
        if len(d):
            bins[f"{lo:g}-{hi:g} m"] = {"n": int(len(d)),
                                        **{f"measured_k>={k}": float((d["n_ego"] >= k).mean()) for k in THRESHOLDS},
                                        "planar_rule": float(d["planar"].mean()), "vertical_check": float(d["vertical"].mean()),
                                        "raycast_all_blockers_k>=5": float((d["rc_A_360"] >= 5).mean())}
    out["visible_fraction_by_range_360"] = bins
    scene = df[df["d_infra"] <= SCENE_RADIUS]
    out["attribution_scene"] = {
        "cohort": f"reference boxes within {SCENE_RADIUS:g} m of a roadside LiDAR; pooled over boxes",
        **{f"k>={k}|cap={cap:g}": attribution(scene, k, cap) for k in (1, 5) for cap in (35.0, 1.0e4)}}
    return out


def cluster_intervals(df, reps=2000, seed=20261128):
    """95% percentile intervals from resampling whole scenarios with replacement."""
    usable = df[~df["in_near_blind"]]
    out = {"method": f"scenario-cluster bootstrap, {usable['scenario'].nunique()} scenarios, {reps} replicates"}
    rs = np.random.default_rng(seed)
    cohorts = [("", cap, usable[usable["range_m"] <= cap]) for cap in RANGE_CAPS]
    cohorts += [("roadside_labelled|", cap, usable[label_cohorts(usable)["roadside_labelled"] & (usable["range_m"] <= cap)])
                for cap in RANGE_CAPS]
    for prefix, cap, d in cohorts:
        cols = {"measured_k>=5": d["n_ego"].to_numpy() >= 5, "planar_rule": d["planar"].to_numpy(),
                "vertical_check": d["vertical"].to_numpy(), "raycast_all_blockers_k>=5": d["rc_A_360"].to_numpy() >= 5,
                "raycast_vehicle_blockers_k>=5": d["rc_B_360"].to_numpy() >= 5}
        code, names = pd.factorize(d["scenario"])
        m = len(names)
        den = np.bincount(code, minlength=m).astype(float)
        pick = rs.integers(0, m, size=(reps, m))
        e = {}
        meas_num = np.bincount(code, weights=cols["measured_k>=5"].astype(float), minlength=m)
        for name, x in cols.items():
            num = np.bincount(code, weights=x.astype(float), minlength=m)
            r = num[pick].sum(axis=1) / den[pick].sum(axis=1)
            e[name] = {"visible": float(x.mean()), "ci95": [float(v) for v in np.percentile(r, [2.5, 97.5])]}
            if name != "measured_k>=5":         # paired difference from the measured fraction, same resamples
                diff = (num - meas_num)[pick].sum(axis=1) / den[pick].sum(axis=1)
                e[name]["minus_measured"] = float(x.mean() - cols["measured_k>=5"].mean())
                e[name]["minus_measured_ci95"] = [float(v) for v in np.percentile(diff, [2.5, 97.5])]
        out[f"{prefix}fov360|range<={cap:g}"] = e
    return out


def tree_digest(root, pattern):
    h = hashlib.sha256()
    n = 0
    for p in sorted(Path(root).rglob(pattern)):
        st = p.stat()
        h.update(f"{p.relative_to(root)}|{st.st_size}\n".encode())
        n += 1
    return {"files": n, "sha256_of_relative_paths_and_sizes": h.hexdigest()}


def self_test():
    """Synthetic checks of the pose convention, the in-box count and the ground estimate."""
    m = pose_matrix(10.0, -4.0, 2.0, 0.0, 90.0, 0.0)
    assert np.allclose(apply(m, np.array([[1.0, 0.0, 0.0]])), [[10.0, -3.0, 2.0]])          # yaw turns x into +y
    assert np.allclose(np.linalg.inv(m) @ m, np.identity(4))
    m = pose_matrix(0, 0, 0, 0, 0, 10.0)                                                      # pitch up lifts x
    assert apply(m, np.array([[1.0, 0.0, 0.0]]))[0, 2] > 0
    box = box_records(pd.DataFrame([{"cx": 10.0, "cy": 0.0, "cz": -1.25, "dx": 4.0, "dy": 2.0, "dz": 1.5,
                                     "yaw": math.pi / 2, "R": yaw_rotation(math.pi / 2)}]))[0]
    pts = np.array([[10.0, 1.5, -1.0], [10.0, 2.5, -1.0], [11.5, 0.0, -1.0], [10.0, 0.0, -1.95], [10.0, 0.0, 0.0]])
    az = np.abs(np.arctan2(pts[:, 1], pts[:, 0])) <= math.radians(60)
    assert count_in_box(pts, az, box) == (1, 1), count_in_box(pts, az, box)                  # only the first point counts
    rs = np.random.default_rng(3)
    xy = rs.uniform(-20, 20, (8000, 2))
    tilt = math.tan(math.radians(3.0))                                                        # road tilted 3 deg in the sensor frame
    ground = np.c_[xy, -1.9 / math.cos(math.radians(3.0)) + tilt * xy[:, 0] + rs.normal(0, 0.02, 8000)]
    clutter = np.c_[rs.uniform(-20, 20, (2000, 2)), rs.uniform(-1.5, 2.0, 2000)]
    assert abs(sensor_height(np.r_[ground, clutter]) - 1.9) < 0.05, sensor_height(np.r_[ground, clutter])
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dataset", choices=["v2x-seq-spd", "v2x-real"])
    ap.add_argument("--root", type=Path, help="dataset root (for v2x-real: one split directory)")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--private-dir", type=Path)
    ap.add_argument("--label", default="", help="suffix for the output file names, e.g. the split")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--max-scenarios", type=int, default=0)
    ap.add_argument("--dair-delta", default="auto", choices=["auto", "none", "plus", "minus"])
    ap.add_argument("--combine-rows", type=Path, nargs="+",
                    help="summarize these stored row tables together instead of reading a dataset")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.combine_rows:
        if not (a.dataset and a.out_dir and a.label):
            ap.error("--combine-rows needs --dataset, --out-dir and --label")
        df = pd.concat([pd.read_parquet(f).assign(split=f.stem) for f in a.combine_rows], ignore_index=True)
        dup = df.drop_duplicates(["scenario", "frame", "ego"]).groupby(["scenario", "frame", "ego"]).ngroups
        a.out_dir.mkdir(parents=True, exist_ok=True)
        res = summarize(df)
        res["intervals_95"] = cluster_intervals(df)
        out = {"description": "Combined summary of stored row tables.", "dataset": {"name": a.dataset, "label": a.label,
               "row_tables": [f.name for f in a.combine_rows], "distinct_ego_frames": int(dup)},
               "provenance": {"script_sha256": rc.sha256(Path(__file__)),
                              "row_table_sha256": {f.name: rc.sha256(f) for f in a.combine_rows}}, "results": res}
        # Carry over each split's own record (inventory, skipped scenarios, settings) when it sits in --out-dir.
        splits = {}
        for f in a.combine_rows:
            part = a.out_dir / f.name.replace("dataset_rows_", "dataset_validation_").replace(".parquet", ".json")
            if part.is_file():
                rec = json.loads(part.read_text())
                splits[rec["dataset"]["label"]] = {"dataset": rec["dataset"], "provenance": rec["provenance"]}
                out.setdefault("settings", rec.get("settings"))
                out.setdefault("limits", rec.get("limits"))
        out["splits"] = splits
        (a.out_dir / f"dataset_validation_{a.dataset}_{a.label}.json").write_text(json.dumps(out, indent=2) + "\n")
        print("wrote", a.out_dir / f"dataset_validation_{a.dataset}_{a.label}.json")
        return
    if not (a.dataset and a.root and a.out_dir and a.private_dir):
        ap.error("--dataset, --root, --out-dir and --private-dir are required")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.private_dir.mkdir(parents=True, exist_ok=True)
    opts = {"delta": a.dair_delta, "max_scenarios": a.max_scenarios}
    data = make_dataset(a.dataset, a.root, opts)
    if isinstance(data, SeqSPD):
        opts["delta"] = data.delta_mode          # workers reuse the chosen option
    idx = list(range(0, len(data), a.frame_step))
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init,
                                      initargs=(a.dataset, a.root, opts, a.threads_per_worker)) as pool:
        got = list(pool.imap(safe_evaluate, idx, chunksize=4))
    failed = [g for g in got if isinstance(g, str)]
    parts = [g for g in got if isinstance(g, pd.DataFrame)]
    if failed:
        print(f"{len(failed)} frames skipped after read errors, e.g. {failed[0]}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    tag = f"{a.dataset}{('_' + a.label) if a.label else ''}"
    df.to_parquet(a.private_dir / f"dataset_rows_{tag}.parquet")
    print(f"{len(idx)} frames, {len(parts)} with boxes, {len(df)} boxes, {time.time() - t0:.0f} s", flush=True)
    import open3d as o3d
    result = {
        "description": "PACO planar rule, vertical check and beam-level ray cast scored against measured onboard "
                       "LiDAR returns inside cooperative reference boxes.",
        "dataset": {"name": a.dataset, "label": a.label, "frames_indexed": len(data), "frame_step": a.frame_step,
                    "frames_skipped_after_read_errors": len(failed),
                    "inventory": tree_digest(a.root, "*.yaml" if a.dataset == "v2x-real" else "*.pcd")},
        "provenance": {"script_sha256": rc.sha256(Path(__file__)), "raycast_module_sha256": rc.sha256(Path(rc.__file__)),
                       "open3d": o3d.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "settings": {"visible_if_returns_at_least": list(THRESHOLDS), "box_margin_xy_m": BOX_MARGIN_XY,
                     "box_floor_skip_m": BOX_FLOOR_SKIP, "box_margin_top_m": BOX_MARGIN_TOP,
                     "rule_sensor": "at the LiDAR origin, heading along the LiDAR x axis, near-blind 1.5 m, no range cap",
                     "rule_blockers": "car and truck classes", "beam_table": rc.DATASET_BEAMS[data.beam_key]["label"],
                     "sensor_height": "per frame, distance from the LiDAR origin to a road plane fitted to nearby low returns"},
        "limits": ["Reference boxes exist only where an agent's annotators labelled an object; unlabelled objects are absent.",
                   "Vehicle and roadside clouds are not exactly simultaneous.",
                   "The rule and the ray cast see only labelled boxes: no buildings, vegetation or unlabelled objects.",
                   "The beam table is an evenly spaced approximation of the real sensor."],
        "results": {**summarize(df), "intervals_95": cluster_intervals(df)}}
    if isinstance(data, SeqSPD):
        result["dataset"]["system_error_offset_handling"] = {"chosen": data.delta_mode,
                                                             "roadside_returns_in_roadside_boxes": getattr(data, "delta_scores", None)}
    if isinstance(data, V2XReal):
        result["dataset"]["scenarios_without_roadside_unit_skipped"] = data.skipped_no_infra
    (a.out_dir / f"dataset_validation_{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", a.out_dir / f"dataset_validation_{tag}.json")


if __name__ == "__main__":
    main()
