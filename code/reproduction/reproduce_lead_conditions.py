#!/usr/bin/env python3
"""Recompute descriptive visibility under geometric lead-vehicle conditions.

These are hypothetical grid poses with a visible near-forward vehicle. They do
not establish actual following, overtaking decisions, or a safety benefit.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _reproduction_paths import parser, prepare

LEAD_RANGE = 25.0    # m: a lead vehicle within this forward range
LEAD_BEAR = 25.0     # deg: within this of straight ahead


def main():
    ap = parser(__doc__)
    a = prepare(ap.parse_args())
    a.n_frames = 800
    a.out = str(a.out_dir / "lead")
    sys.path.insert(0, str(a.source_dir))
    from parametric_ego_sweep import SensorConfig, DEFAULT_APPROACHES, compute_ego_occlusion

    sensor = SensorConfig(fov_deg=120.0)
    egos = [p for lane in DEFAULT_APPROACHES for p in lane.sample_positions()]
    df = pd.read_parquet(a.tracks, columns=["frame_idx", "track_id", "class_name",
                                            "bbox_center_x", "bbox_center_y", "bbox_dx",
                                            "bbox_dy", "bbox_yaw"])
    frames = np.sort(df["frame_idx"].unique())
    sample = frames[np.linspace(0, len(frames) - 1, min(a.n_frames, len(frames))).astype(int)]
    by_frame = {f: g for f, g in df[df["frame_idx"].isin(sample)].groupby("frame_idx")}
    print(f"frames sampled={len(sample)} egos={len(egos)}")

    sum_shadow = {"car": 0, "truck": 0}      # total road users hidden by occluders of this class
    n_occ = {"car": 0, "truck": 0}           # number of distinct occluders of this class that hid >=1
    occ_by = {"car": 0, "truck": 0}          # occlusions attributed to this occluder class
    n_eval = 0
    obs_all = 0.0
    # Geometric lead-truck condition at hypothetical grid poses
    n_lead_truck = 0
    obs_lead_truck = 0.0
    hidden_by_lead_truck = 0.0   # all truck-attributed occlusions in the lead-truck condition, not only the selected lead truck
    vis_lead_truck = 0.0
    tot_lead_truck = 0.0
    n_lead_car = 0
    obs_lead_car = 0.0

    for fi in sample:
        g = by_frame.get(fi)
        if g is None or g.empty:
            continue
        cls = {int(r.track_id): str(r.class_name) for r in g.itertuples(index=False)}
        for (ex, ey, eh) in egos:
            res = compute_ego_occlusion(ex, ey, eh, g, sensor)
            if not res:
                continue
            n_eval += 1
            total = len(res)
            visible = sum(1 for v in res.values() if v["visible"])
            obs_all += visible / total

            shadow = {}  # occluder track -> count hidden
            occ_truck = 0
            for tid, v in res.items():
                if v["reason"] == "occluded" and v["occluded_by"] is not None:
                    b = v["occluded_by"]; bclass = cls.get(b, "car")
                    if bclass in occ_by:
                        occ_by[bclass] += 1
                    shadow[b] = shadow.get(b, 0) + 1
                    if bclass == "truck":
                        occ_truck += 1
            for b, cnt in shadow.items():
                bclass = cls.get(b, "car")
                if bclass in n_occ:
                    n_occ[bclass] += 1; sum_shadow[bclass] += cnt

            # lead vehicle: visible vehicle near-forward and close
            lead = None
            for tid, v in res.items():
                if v["class_name"] in ("car", "truck") and v["visible"] \
                   and abs(v["bearing_rel_deg"]) < LEAD_BEAR and v["range_m"] < LEAD_RANGE:
                    if lead is None or v["range_m"] < lead[1]:
                        lead = (v["class_name"], v["range_m"])
            if lead and lead[0] == "truck":
                n_lead_truck += 1
                obs_lead_truck += visible / total
                hidden_by_lead_truck += occ_truck
                vis_lead_truck += visible
                tot_lead_truck += total
            elif lead and lead[0] == "car":
                n_lead_car += 1
                obs_lead_car += visible / total

    truck_shadow = sum_shadow["truck"] / max(n_occ["truck"], 1)
    car_shadow = sum_shadow["car"] / max(n_occ["car"], 1)
    print(f"\nObservations: {n_eval}")
    print(f"Occlusion shadow per occluder:  car={car_shadow:.2f}  truck={truck_shadow:.2f}  (truck/car={truck_shadow/car_shadow:.1f}x)")
    tot_occ = occ_by["car"] + occ_by["truck"]
    print(f"Share of occlusions attributed to trucks: {occ_by['truck']/max(tot_occ,1):.3f}")
    print(f"Overall onboard observability: {obs_all/n_eval:.3f}")
    print(f"\nGrid lead-truck condition:  P={n_lead_truck/n_eval:.3f}  onboard_obs={obs_lead_truck/max(n_lead_truck,1):.3f}"
          f"  hidden_by_trucks_in_condition={hidden_by_lead_truck/max(n_lead_truck,1):.2f} per ego-frame"
          f"  onboard_visible={vis_lead_truck/max(n_lead_truck,1):.2f}")
    print(f"Grid lead-car condition:    P={n_lead_car/n_eval:.3f}  onboard_obs={obs_lead_car/max(n_lead_car,1):.3f}")

    import json
    out_data={k:v for k,v in locals().copy().items() if k in ["sum_shadow","n_occ","occ_by","n_eval","obs_all","n_lead_truck","obs_lead_truck","hidden_by_lead_truck","vis_lead_truck","tot_lead_truck","n_lead_car","obs_lead_car","truck_shadow","car_shadow"]}
    Path(a.out+".json").write_text(json.dumps(out_data,indent=2)+"\n")
    # ---- figure ----
    obs_lt = obs_lead_truck / max(n_lead_truck, 1)
    vis_lt = vis_lead_truck / max(n_lead_truck, 1)
    hid_lt = hidden_by_lead_truck / max(n_lead_truck, 1)
    tot_lt = tot_lead_truck / max(n_lead_truck, 1)
    other_lt = max(tot_lt - vis_lt - hid_lt, 0.0)
    print(f"  (geometric lead-truck condition, per ego-frame: visible {vis_lt:.2f} + truck-attributed occlusions {hid_lt:.2f} + other-hidden {other_lt:.2f} = {tot_lt:.2f})")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.4, 3.8))

    axA.bar(["Car", "Truck"], [car_shadow, truck_shadow], color=["#9ecae1", "#D55E00"],
            edgecolor="black", linewidth=0.5, width=0.55)
    for i, val in enumerate([car_shadow, truck_shadow]):
        axA.text(i, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axA.set_ylabel("Road users hidden per occluding vehicle")
    axA.set_title("(a) Occlusion shadow by vehicle type", fontsize=10)
    axA.set_ylim(0, max(car_shadow, truck_shadow) * 1.3)
    axA.grid(True, axis="y", alpha=0.3)

    axB.bar([0], [vis_lt], color="#009E73", edgecolor="black", linewidth=0.5, width=0.5, label="onboard-visible")
    axB.bar([0], [hid_lt], bottom=[vis_lt], color="#D55E00", edgecolor="black", linewidth=0.5, width=0.5,
            label="occluded by trucks")
    axB.bar([0], [other_lt], bottom=[vis_lt + hid_lt], color="#C0C0C0", edgecolor="black", linewidth=0.5, width=0.5,
            label="otherwise hidden")
    axB.text(0, vis_lt / 2, f"{vis_lt:.1f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    axB.text(0, vis_lt + hid_lt / 2, f"{hid_lt:.1f}", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    axB.text(0, vis_lt + hid_lt + other_lt / 2, f"{other_lt:.1f}", ha="center", va="center", fontsize=8, color="#333", fontweight="bold")
    axB.annotate("Ideal V2I\nreference", xy=(0.27, vis_lt + (hid_lt + other_lt) / 2),
                 xytext=(0.95, vis_lt + (hid_lt + other_lt) / 2), fontsize=7.5, va="center",
                 arrowprops=dict(arrowstyle="->", color="#7B3294", lw=1.2), color="#7B3294")
    axB.set_xticks([0]); axB.set_xticklabels(["geometric lead-truck condition"])
    axB.set_ylabel("Road users per ego-frame")
    axB.set_title(f"(b) Geometric lead-truck condition: onboard {obs_lt:.0%}", fontsize=10)
    axB.set_xlim(-0.7, 2.0)
    axB.legend(fontsize=7.2, loc="upper right", framealpha=0.95)
    axB.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        fig.savefig(f"{a.out}.{fmt}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
