#!/usr/bin/env python3
"""Block-bootstrap uncertainty intervals for the T-ITS information-attribution tasks.

A circular moving-block bootstrap resamples contiguous blocks of frames, so serial dependence
between neighboring frames, poses and candidate pair-frames is retained inside each block.
Every task value is a ratio of per-frame sums; baseline, upgrade and their differences use the
same resampled blocks.  Percentile 95% intervals are reported for 30, 60, 120 (reference) and
240 s blocks where the analysis interval holds at least four blocks.  Candidate-based tasks
also receive a pair-cluster bootstrap that resamples unordered road-user pairs.

The intervals describe temporal sampling variability within one recording at one site.  They
do not cover site-to-site variation, detection or tracking error, or visibility-model error.

Two descriptive summaries accompany the intervals: the candidate-based tasks recomputed in
consecutive 200 s windows, and the ego conflict-partner task on stricter candidate subsets.
Inputs include private per-configuration and per-perspective tables; the output JSON holds
aggregates only and no track identifiers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

VEHICLES = {"car", "truck"}
BLOCKS_S = (30, 60, 120, 240)
REFERENCE_S = 120
FRAME_RATE_HZ = 10
WINDOW_FRAMES = 2000
FIELDS = ("baseline", "upgrade", "onboard_recoverable", "infrastructure_complementary")


def frame_sums(df, frame_col, cols, lo, hi):
    out = np.zeros((hi - lo + 1, len(cols)))
    idx = df[frame_col].to_numpy(int) - lo
    for k, c in enumerate(cols):
        np.add.at(out[:, k], idx, df[c].to_numpy(float))
    return out


def circular_block_sums(X, block, replicates, rng):
    """Column sums of `replicates` circular moving-block resamples of the rows of X."""
    n, m = X.shape
    k = int(np.ceil(n / block))
    cs = np.vstack([np.zeros((1, m)), np.cumsum(np.vstack([X, X]), axis=0)])
    starts = rng.integers(0, n, size=(replicates, k))
    S = np.zeros((replicates, m))
    for j in range(k):
        length = block if j < k - 1 else n - (k - 1) * block
        S += cs[starts[:, j] + length] - cs[starts[:, j]]
    return S


def shares(S):
    """Columns: baseline sum, upgrade sum, denominator."""
    with np.errstate(divide="ignore", invalid="ignore"):
        b = S[..., 0] / S[..., 2]; u = S[..., 1] / S[..., 2]
    return dict(baseline=b, upgrade=u, onboard_recoverable=u - b, infrastructure_complementary=1 - u)


def interval(samples):
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def block_entry(X, replicates, seed):
    n = len(X)
    entry = {"estimate": {k: float(v) for k, v in shares(X.sum(axis=0)).items()}, "block_ci95": {}}
    for seconds in BLOCKS_S:
        block = seconds * FRAME_RATE_HZ
        if 4 * block > n:
            continue
        S = circular_block_sums(X, block, replicates, np.random.default_rng(seed))
        entry["block_ci95"][str(seconds)] = {k: interval(v) for k, v in shares(S).items()}
    available = [int(k) for k in entry["block_ci95"]]
    entry["reference_block_s"] = REFERENCE_S if REFERENCE_S in available else (max(available) if available else None)
    return entry


def pair_cluster(df, cols, replicates, seed):
    g = df.groupby("pair_key")[cols].sum().to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), size=(replicates, len(g)))
    return {k: interval(v) for k, v in shares(g[idx].sum(axis=1)).items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis-dir", type=Path, required=True)
    ap.add_argument("--near-misses", type=Path, required=True, help="Candidate table used for the analysis.")
    ap.add_argument("--replicates", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261124)
    a = ap.parse_args()
    d = a.analysis_dir
    attribution = json.loads((d / "information_attribution.json").read_text())
    published = {t["task_id"]: t for t in attribution["tasks"]}
    temporal_summary = json.loads((d / "temporal/behavioral_observability_summary.json").read_text())
    lo, hi = temporal_summary["design"]["frame_window_inclusive"]
    tasks = {}

    paired = pd.read_parquet(d / "paired_per_configuration.parquet")
    s_lo, s_hi = int(paired.frame_idx.min()), int(paired.frame_idx.max())
    for key in ("scene", "nearby", "conflict_zone"):
        z = paired.loc[paired[key + "_total"] > 0]
        z = pd.DataFrame({"frame_idx": z.frame_idx, "b": z[key + "_b"] / z[key + "_total"],
                          "u": z[key + "_u"] / z[key + "_total"], "n": 1.0})
        tasks[key] = block_entry(frame_sums(z, "frame_idx", ["b", "u", "n"], s_lo, s_hi), a.replicates, a.seed)
        tasks[key]["frame_interval"] = [s_lo, s_hi]
    inside = paired.loc[paired.frame_idx.between(lo, hi)]
    for key in ("both", "any"):
        X = frame_sums(inside, "frame_idx", [key + "_b", key + "_u", "pairs_total"], lo, hi)
        tasks["third_party_" + key] = block_entry(X, a.replicates, a.seed)
        tasks["third_party_" + key]["frame_interval"] = [lo, hi]

    partner = pd.read_csv(d / "private_temporal/candidate_perspective_frames.csv")
    partner["pair_key"] = (np.minimum(partner.ego_tid, partner.partner_tid).astype(str) + ":"
                           + np.maximum(partner.ego_tid, partner.partner_tid).astype(str))
    partner["b"] = partner.fov_120_visible.astype(float); partner["u"] = partner.fov_360_visible.astype(float)
    partner["n"] = 1.0
    windows = pd.read_csv(d / "private_temporal/ordered_perspective_windows.csv")
    windows = windows.loc[windows.horizon_s == 2].assign(n=1.0)
    windows = windows.rename(columns={"fov_120_visible_fraction": "b", "fov_360_visible_fraction": "u"})

    def candidate_entry(df, frame_col):
        e = block_entry(frame_sums(df, frame_col, ["b", "u", "n"], lo, hi), a.replicates, a.seed)
        e["pair_cluster_ci95"] = pair_cluster(df, ["b", "u", "n"], a.replicates, a.seed)
        e["n_units"] = int(len(df)); e["n_unordered_pairs"] = int(df.pair_key.nunique())
        e["frame_interval"] = [lo, hi]
        return e

    tasks["ego_partner"] = candidate_entry(partner, "frame_idx")
    tasks["temporal_partner"] = candidate_entry(windows, "anchor_frame")
    for key, entry in tasks.items():
        for f in FIELDS:
            assert abs(entry["estimate"][f] - published[key][f]) < 1e-9, (key, f)

    # Stricter candidate subsets for the ego conflict-partner task.
    cand = pd.read_parquet(a.near_misses)
    cand["pair_key"] = (np.minimum(cand.track_id_a, cand.track_id_b).astype(str) + ":"
                        + np.maximum(cand.track_id_a, cand.track_id_b).astype(str))
    static = (np.hypot(cand.vx_a, cand.vy_a) < 0.3) | (np.hypot(cand.vx_b, cand.vy_b) < 0.3)
    cand["both_moving"] = ~static
    cand["cpa_supported"] = cand.ttc.notna() & (cand.ttc > 0) & (cand.ttc <= 3) & (cand.closest_sep <= 1.5)
    veh_a = cand.class_a.str.lower().isin(VEHICLES); veh_b = cand.class_b.str.lower().isin(VEHICLES)
    population = {"pair_frames": int(len(cand)), "unordered_pairs": int(cand.pair_key.nunique()),
                  "frames_with_candidates": int(cand.frame_idx.nunique()),
                  "vehicle_involved_pair_frames": int((veh_a | veh_b).sum()),
                  "vehicle_involved_pairs": int(cand.loc[veh_a | veh_b, "pair_key"].nunique()),
                  "vehicle_vehicle_pair_frames": int((veh_a & veh_b).sum()),
                  "finite_tcpa_pair_frames": int(cand.ttc.notna().sum()),
                  "proximity_only_pair_frames": int(cand.ttc.isna().sum()),
                  "ordered_ego_partner_frames": int(len(partner))}
    assert population["vehicle_involved_pair_frames"] + population["vehicle_vehicle_pair_frames"] == len(partner)
    merged = partner.merge(cand[["frame_idx", "pair_key", "both_moving", "cpa_supported"]],
                           on=["frame_idx", "pair_key"], how="left", validate="many_to_one")
    assert merged.both_moving.notna().all()
    subsets = {}
    for name, mask in (("all_candidates", np.ones(len(merged), bool)),
                       ("both_moving_at_least_0p3_mps", merged.both_moving.to_numpy(bool)),
                       ("cpa_within_3s_and_1p5m", merged.cpa_supported.to_numpy(bool))):
        z = merged.loc[mask]
        e = candidate_entry(z, "frame_idx")
        reasons = {f"fov_{fov}": z[f"fov_{fov}_reason"].value_counts(normalize=True).to_dict() for fov in (120, 360)}
        subsets[name] = {**e, "share_of_perspective_frames": float(mask.mean()), "status_fractions": reasons,
                         "median_partner_range_m": float(z.partner_range_m.median())}

    # Candidate-based tasks in consecutive 200 s windows (complete windows only).
    rows = []
    n_windows = (hi - lo + 1) // WINDOW_FRAMES
    partner_w = (partner.frame_idx - lo) // WINDOW_FRAMES; temporal_w = (windows.anchor_frame - lo) // WINDOW_FRAMES
    for k in range(n_windows):
        p = partner.loc[partner_w == k]; t = windows.loc[temporal_w == k]
        row = {"frames": [lo + k * WINDOW_FRAMES, lo + (k + 1) * WINDOW_FRAMES - 1],
               "ego_partner_n": int(len(p)), "temporal_partner_n": int(len(t))}
        for label, z in (("ego_partner", p), ("temporal_partner", t)):
            row[label + "_baseline"] = float(z.b.mean()) if len(z) else None
            row[label + "_upgrade"] = float(z.u.mean()) if len(z) else None
        rows.append(row)
    variation = {"window_frames": WINDOW_FRAMES, "complete_windows": n_windows, "windows": rows, "range": {}}
    if n_windows:
        w = pd.DataFrame(rows)
        for label in ("ego_partner", "temporal_partner"):
            for name, values in (("baseline", w[label + "_baseline"]), ("infrastructure_complementary", 1 - w[label + "_upgrade"])):
                variation["range"][f"{label}_{name}"] = {"min": float(values.min()), "median": float(values.median()),
                                                           "max": float(values.max())}

    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out = {"method": {"bootstrap": "circular moving-block bootstrap over frames; percentile 95% intervals",
                      "replicates": a.replicates, "seed": a.seed, "block_lengths_s": list(BLOCKS_S),
                      "reference_block_s": REFERENCE_S, "frame_rate_hz": FRAME_RATE_HZ,
                      "pair_cluster": "resamples unordered road-user pairs with replacement (candidate-based tasks)",
                      "scope": "temporal sampling variability within one recording at one site; excludes site-to-site variation, detection or tracking error, and visibility-model error"},
           "tasks": tasks, "candidate_population": population, "ego_partner_candidate_subsets": subsets, "window_variation": variation,
           "provenance": {"script_sha256": digest(__file__), "candidates_sha256": digest(a.near_misses),
                          "information_attribution_sha256": digest(d / "information_attribution.json"),
                          "versions": {"numpy": np.__version__, "pandas": pd.__version__}}}
    (d / "uncertainty.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    # uncertainty.json holds aggregates only; pin it with the other released aggregates.
    manifest_path = d / "TITS_RESULT_MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["files"] = [row for row in manifest["files"] if row["path"] != "uncertainty.json"]
        manifest["files"].append({"path": "uncertainty.json", "sha256": digest(d / "uncertainty.json"),
                                  "bytes": (d / "uncertainty.json").stat().st_size})
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    for key, entry in tasks.items():
        ref = entry["reference_block_s"]
        ci = entry["block_ci95"][str(ref)]["infrastructure_complementary"] if ref else None
        print(f"{key:18s} infra {entry['estimate']['infrastructure_complementary']:.4f}  95% CI ({ref} s blocks) {ci}")


if __name__ == "__main__":
    main()
