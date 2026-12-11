#!/usr/bin/env python3
"""Distance-or-CPA candidate screening for an arbitrary frame range.

Vectorized port of the roadside pipeline's ``near_miss.py`` screening step, using the
parameters recorded in the source run manifest: every unordered pair of tracked objects in a
frame, edge-distance threshold 1.5 m, closest point of approach within 0-3 s, 0.1 s frame
period, 0.3 m radius buffer, approaching pairs only, and |minimum separation| <= 5 m.
Velocities are backward differences to the previous sample of the same track.

On the original screening input (frames 6001-8000) this port reproduces the original
5,985-row candidate table key for key, with numeric differences below 1e-14; ``--compare``
repeats that check.  Applied to the full tracking table it yields the full-record candidate
table used by the T-ITS analysis.  The original table contains pedestrian-pedestrian pairs
and zero-speed objects, so the class and static-object filters are off by default.
Outputs contain track identifiers and must stay outside the public release.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

VEHICLE = {"car", "truck", "vehicle", "bus", "van"}
VRU = {"pedestrian", "bike", "bicycle", "cyclist", "motorcycle"}
COLUMNS = ["run_id", "frame_idx", "frame_id", "track_id_a", "track_id_b", "class_a", "class_b",
           "center_dist", "edge_dist", "closest_sep", "min_separation", "ttc", "approaching",
           "vx_a", "vy_a", "vx_b", "vy_b", "bbox_center_x_a", "bbox_center_y_a", "bbox_center_x_b",
           "bbox_center_y_b", "bbox_dx_a", "bbox_dy_a", "bbox_yaw_a", "bbox_dx_b", "bbox_dy_b",
           "bbox_yaw_b", "detection_id_a", "detection_id_b"]


def add_velocities(tracks: pd.DataFrame, frame_period: float) -> pd.DataFrame:
    """Backward finite difference to the previous sample of the same track (0 at the first)."""
    t = tracks.sort_values(["track_id", "frame_idx"]).copy()
    g = t.groupby("track_id")
    dt = (t["frame_idx"] - g["frame_idx"].shift(1)) * frame_period
    dt = dt.replace(0, np.nan)
    t["vx"] = ((t["bbox_center_x"] - g["bbox_center_x"].shift(1)) / dt).fillna(0.0)
    t["vy"] = ((t["bbox_center_y"] - g["bbox_center_y"].shift(1)) / dt).fillna(0.0)
    return t


def screen(tracks: pd.DataFrame, *, distance_thresh=1.5, min_ttc=0.0, max_ttc=3.0,
           frame_period=0.1, radius_buffer=0.3, require_approaching=True, max_abs_min_sep=5.0,
           class_static_filters=False, static_speed_thresh=0.3) -> pd.DataFrame:
    t = add_velocities(tracks, frame_period)
    out = []
    for frame_idx, g in t.groupby("frame_idx", sort=True):
        n = len(g)
        if n < 2:
            continue
        i, j = np.triu_indices(n, k=1)
        x = g["bbox_center_x"].to_numpy(float); y = g["bbox_center_y"].to_numpy(float)
        vx = g["vx"].to_numpy(float); vy = g["vy"].to_numpy(float)
        radius = 0.5 * np.hypot(g["bbox_dx"].to_numpy(float), g["bbox_dy"].to_numpy(float)) + radius_buffer
        dx = x[j] - x[i]; dy = y[j] - y[i]
        rvx = vx[j] - vx[i]; rvy = vy[j] - vy[i]
        center = np.sqrt(dx * dx + dy * dy)
        edge = center - (radius[i] + radius[j])
        rel2 = rvx * rvx + rvy * rvy
        dot = dx * rvx + dy * rvy
        approaching = (rel2 > 1e-6) & (dot < 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tca = np.where(approaching, -dot / rel2, np.nan)
        has_ttc = approaching & (tca >= min_ttc) & (tca <= max_ttc)
        cx = dx + rvx * tca; cy = dy + rvy * tca
        closest = np.where(has_ttc, np.sqrt(cx * cx + cy * cy) - (radius[i] + radius[j]), edge)
        min_sep = np.minimum(edge, closest)
        keep = np.ones(len(i), dtype=bool)
        if require_approaching:
            keep &= approaching
        if class_static_filters:
            cls = g["class_name"].to_numpy()
            vru = np.isin(cls, list(VRU)); veh = np.isin(cls, list(VEHICLE))
            static = np.hypot(vx, vy) < static_speed_thresh
            keep &= ~(vru[i] & vru[j])
            keep &= ~((vru[i] & static[i]) | (vru[j] & static[j]))
            keep &= ~((veh[i] & static[i]) | (veh[j] & static[j]))
        if max_abs_min_sep:
            keep &= ~(np.abs(min_sep) > max_abs_min_sep)
        keep &= ~(min_sep > distance_thresh)
        if not keep.any():
            continue
        i, j = i[keep], j[keep]
        tid = g["track_id"].to_numpy()
        swap = tid[i] > tid[j]
        a = np.where(swap, j, i); b = np.where(swap, i, j)
        col = lambda name: g[name].to_numpy()
        frame_id = col("frame_id")
        out.append(pd.DataFrame({
            "run_id": col("run_id")[a], "frame_idx": int(frame_idx), "frame_id": frame_id[a],
            "track_id_a": tid[a], "track_id_b": tid[b],
            "class_a": col("class_name")[a], "class_b": col("class_name")[b],
            "center_dist": center[keep], "edge_dist": edge[keep], "closest_sep": closest[keep],
            "min_separation": min_sep[keep], "ttc": np.where(has_ttc[keep], tca[keep], np.nan),
            "approaching": approaching[keep],
            "vx_a": vx[a], "vy_a": vy[a], "vx_b": vx[b], "vy_b": vy[b],
            "bbox_center_x_a": x[a], "bbox_center_y_a": y[a], "bbox_center_x_b": x[b], "bbox_center_y_b": y[b],
            "bbox_dx_a": col("bbox_dx")[a], "bbox_dy_a": col("bbox_dy")[a], "bbox_yaw_a": col("bbox_yaw")[a],
            "bbox_dx_b": col("bbox_dx")[b], "bbox_dy_b": col("bbox_dy")[b], "bbox_yaw_b": col("bbox_yaw")[b],
            "detection_id_a": col("detection_id")[a], "detection_id_b": col("detection_id")[b]}))
    if not out:
        return pd.DataFrame(columns=COLUMNS)
    res = pd.concat(out, ignore_index=True)[COLUMNS]
    res["_ttc_sort"] = res["ttc"].fillna(1e9)
    res = res.sort_values(["min_separation", "_ttc_sort"], kind="stable").drop(columns="_ttc_sort")
    return res.reset_index(drop=True)


def compare(new: pd.DataFrame, ref: pd.DataFrame) -> dict:
    key = ["frame_idx", "track_id_a", "track_id_b"]
    m = new.merge(ref, on=key, how="outer", suffixes=("_new", "_ref"), indicator=True)
    both = m[m["_merge"] == "both"]
    report = {"rows_new": len(new), "rows_ref": len(ref), "matched_keys": len(both),
              "only_new": int((m["_merge"] == "left_only").sum()),
              "only_ref": int((m["_merge"] == "right_only").sum())}
    worst = 0.0
    for c in ["center_dist", "edge_dist", "closest_sep", "min_separation", "ttc", "vx_a", "vy_a", "vx_b", "vy_b"]:
        a = both[c + "_new"].to_numpy(float); b = both[c + "_ref"].to_numpy(float)
        same_nan = np.isnan(a) == np.isnan(b)
        diff = np.nanmax(np.abs(a - b)) if np.isfinite(a - b).any() else 0.0
        report[c] = {"max_abs_diff": float(diff), "nan_pattern_equal": bool(same_nan.all())}
        worst = max(worst, float(diff))
    report["class_equal"] = bool((both["class_a_new"] == both["class_a_ref"]).all()
                                 and (both["class_b_new"] == both["class_b_ref"]).all())
    report["max_abs_numeric_diff"] = worst
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--class-static-filters", action="store_true")
    ap.add_argument("--compare", type=Path, help="Original candidate table to compare against.")
    ap.add_argument("--frame-lo", type=int); ap.add_argument("--frame-hi", type=int)
    args = ap.parse_args()
    tracks = pd.read_parquet(args.tracks)
    res = screen(tracks, class_static_filters=args.class_static_filters)
    if args.frame_lo is not None:
        res = res[res.frame_idx.between(args.frame_lo, args.frame_hi)].reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(args.out, index=False)
    print(f"rows={len(res)} frames={res.frame_idx.nunique()} pairs={res[['track_id_a','track_id_b']].drop_duplicates().shape[0]}"
          f" frame_range={res.frame_idx.min()}-{res.frame_idx.max()}")
    if args.compare:
        import json
        print(json.dumps(compare(res, pd.read_parquet(args.compare)), indent=1))


if __name__ == "__main__":
    main()
