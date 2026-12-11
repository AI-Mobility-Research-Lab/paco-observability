#!/usr/bin/env python3
"""Render T-ITS sensitivity and temporal figures from recomputed CSV/JSON.

Input directory must contain sensitivity_summary.csv, sensitivity_provenance.json,
vertical_rerun.json, and temporal/{aggregate_timecourse,aggregate_summary}.csv.
There are no copied manuscript results or inferred uncertainty intervals here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from generate_tits_framework import COLORS, ROOT, configure


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def style(ax, percent=True):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E3E9EE", lw=0.65)
    ax.tick_params(length=3, color=COLORS["line"], labelsize=8.1, pad=3)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["line"])
        ax.spines[side].set_linewidth(0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if percent:
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def fraction(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid fraction: {value}")
    return value


def finish(fig, stem, sources, extra):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = list(fig.texts)
    for ax in fig.axes:
        artists.extend(ax.texts)
        artists.extend(ax.get_xticklabels())
        artists.extend(ax.get_yticklabels())
        artists.extend([ax.xaxis.label, ax.yaxis.label, ax.title])
        if ax.get_legend():
            artists.extend(ax.get_legend().get_texts())
    for legend in fig.legends:
        artists.extend(legend.get_texts())
    artists = [artist for artist in artists if artist.get_text() and artist.get_visible()]
    overflow = []
    for artist in artists:
        bbox = artist.get_window_extent(renderer)
        if bbox.x0 < 0 or bbox.y0 < 0 or bbox.x1 > fig.bbox.x1 or bbox.y1 > fig.bbox.y1:
            overflow.append(artist.get_text())
    audit = {
        "figure": stem.name,
        "size_inches": list(fig.get_size_inches()),
        "minimum_font_pt": min(artist.get_fontsize() for artist in artists),
        "canvas_text_overflow": overflow,
        "inputs_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        **extra,
    }
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": f"PACO {stem.name}", "Creator": Path(__file__).name, "CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    plt.close(fig)
    if overflow:
        raise RuntimeError(f"Text exceeds canvas: {overflow}")
    return audit


def sensitivity(directory, output):
    configure()
    csv_path = directory / "sensitivity_summary.csv"
    provenance_path = directory / "sensitivity_provenance.json"
    vertical_path = directory / "vertical_rerun.json"
    rows = read_csv(csv_path)
    provenance = json.loads(provenance_path.read_text())
    vertical = json.loads(vertical_path.read_text())
    if provenance["frame_ids"] != vertical["frame_ids"]:
        raise ValueError("Sensitivity and vertical panels do not use identical frames")
    n_frames = len(provenance["frame_ids"])
    n_egos = int(vertical["n_egos"])
    width, height = 7.16, 3.55
    fig = plt.figure(figsize=(width, height))
    axes = [fig.add_axes((x / width, 0.61 / height, 1.72 / width, 2.10 / height)) for x in (0.60, 2.96, 5.32)]
    for ax in axes:
        style(ax)
    colors = {120: COLORS["base"], 360: COLORS["onboard"]}
    legend_handles = [Line2D([], [], color=colors[fov], marker="o", ms=3.5, lw=1.5, label=f"{fov}° onboard") for fov in (120, 360)]
    legend_handles.append(Line2D([], [], color=COLORS["muted"], ls="--", lw=1.1, label="Planar reference in C"))
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=8.3, handlelength=2.3)
    titles = ("A  Angular coverage", "B  Sensing range", "C  Vertical sensitivity")
    notes = ("35 m; configuration mean", "Configuration mean", "35 m; pooled observations")
    for x, title, note in zip((0.60, 2.96, 5.32), titles, notes):
        fig.text(x / width, 3.04 / height, title, fontsize=9.4, weight="bold", color=COLORS["ink"])
        fig.text(x / width, 2.84 / height, note, fontsize=8.1, color=COLORS["muted"])

    fov_rows = sorted((row for row in rows if float(row["range_m"]) == 35), key=lambda row: float(row["fov_deg"]))
    fovs = [float(row["fov_deg"]) for row in fov_rows]
    scene = [fraction(row["scene"]) for row in fov_rows]
    if len(fovs) != len(set(fovs)):
        raise ValueError("Duplicate FOV samples")
    axes[0].plot(fovs, scene, color=COLORS["muted"], marker="o", ms=3.3, lw=1.5)
    for fov in (120, 360):
        axes[0].scatter([fov], [scene[fovs.index(fov)]], color=colors[fov], s=27, zorder=4)
    axes[0].set_xlim(50, 370)
    axes[0].set_xticks([60, 120, 180, 270, 360])
    axes[0].set_xlabel("Horizontal FOV (deg)", fontsize=8.5, labelpad=5)
    fig.text(0.085 / width, 1.66 / height, "Visible fraction", fontsize=8.5, rotation=90, va="center", ha="center")

    for fov in (120, 360):
        range_rows = sorted((row for row in rows if float(row["fov_deg"]) == fov), key=lambda row: float(row["range_m"]))
        ranges = [float(row["range_m"]) for row in range_rows]
        if len(ranges) != len(set(ranges)):
            raise ValueError("Duplicate range samples")
        axes[1].plot(ranges, [fraction(row["scene"]) for row in range_rows], color=colors[fov], marker="o", ms=3.3, lw=1.5)
    axes[1].set_xlim(30, 205)
    axes[1].set_xticks([35, 100, 200])
    axes[1].set_xlabel("Sensing range (m)", fontsize=8.5, labelpad=5)

    heights = [float(value) for value in vertical["height_grid_m"]]
    for fov in (120, 360):
        item = vertical["results"][str(fov)]
        values = [fraction(value) for value in item["height_curve"]]
        if len(values) != len(heights):
            raise ValueError("Vertical sensitivity dimensions differ")
        axes[2].plot(heights, values, color=colors[fov], marker="o", ms=3.3, lw=1.5)
        axes[2].axhline(fraction(item["baseline"]), color=colors[fov], ls="--", lw=1.1, alpha=0.8)
    axes[2].set_xlim(min(heights) - 0.08, max(heights) + 0.08)
    axes[2].set_xticks([1.5, 2.0, 3.0, 4.0])
    axes[2].set_xlabel("Sensor height (m)", fontsize=8.5, labelpad=5)
    fig.text(0.10 / width, 0.12 / height, f"Same {n_frames:,} frames and {n_egos} ego poses; aggregation differs as labeled. Vertical geometry is a model sensitivity.", fontsize=8.1, color=COLORS["muted"])
    return finish(fig, output / "sensitivity", [csv_path, provenance_path, vertical_path], {"frame_count": n_frames, "ego_poses": n_egos, "vertical_object_frame_pose_count": vertical["n_object_frame_ego_observations"]})


def temporal(directory, output):
    configure()
    curve_path = directory / "temporal/aggregate_timecourse.csv"
    summary_path = directory / "temporal/aggregate_summary.csv"
    choose = lambda row: row["cohort"] == "eligible_2s" and row["group_by"] == "all" and row["group"] == "all"
    curves = [row for row in read_csv(curve_path) if choose(row)]
    summaries = [row for row in read_csv(summary_path) if choose(row)]
    if len(summaries) != 2 or {int(row["fov_deg"]) for row in summaries} != {120, 360}:
        raise ValueError("Expected one two-second summary per onboard configuration")
    n_perspectives = {int(row["n_ordered_perspectives"]) for row in curves + summaries}
    n_pairs = {int(row["n_unordered_pairs"]) for row in curves + summaries}
    if len(n_perspectives) != 1 or len(n_pairs) != 1:
        raise ValueError("Temporal configurations use different cohorts")
    width, height = 7.16, 3.35
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0.68 / width, 0.71 / height, 3.85 / width, 1.99 / height))
    bar_ax = fig.add_axes((5.31 / width, 0.71 / height, 1.72 / width, 1.99 / height))
    style(ax)
    style(bar_ax, percent=False)
    colors = {120: COLORS["base"], 360: COLORS["onboard"]}
    fig.text(0.68 / width, 2.91 / height, "A  Availability over the encounter", fontsize=9.5, weight="bold", color=COLORS["ink"])
    fig.text(5.31 / width, 2.91 / height, "B  Mean unavailability", fontsize=9.1, weight="bold", color=COLORS["ink"])
    handles = [Line2D([], [], color=colors[fov], marker="o", ms=3.2, lw=1.6, label=f"{label} {fov}°") for fov, label in ((120, "Baseline"), (360, "Sensing change"))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.68 / width, 1), ncol=2, frameon=False, fontsize=8.4, handlelength=2.3)
    audit_rows = []
    common_lags = None
    for index, fov in enumerate((120, 360)):
        data = sorted((row for row in curves if int(row["fov_deg"]) == fov), key=lambda row: float(row["lag_s"]))
        lags = [float(row["lag_s"]) for row in data]
        values = [fraction(row["visible_fraction"]) for row in data]
        if len(set(lags)) != len(lags) or not lags or max(lags) >= 0:
            raise ValueError("Temporal plot must use unique pre-landmark samples")
        if common_lags is not None and lags != common_lags:
            raise ValueError("Temporal configurations have unmatched sample times")
        common_lags = lags
        summary = next(row for row in summaries if int(row["fov_deg"]) == fov)
        mean = fraction(summary["mean_visible_fraction"])
        duration = float(summary["mean_unavailable_time_s"])
        horizon = float(summary["horizon_s"])
        if not math.isclose(sum(values) / len(values), mean, abs_tol=1e-9):
            raise ValueError("Curve mean and summary visibility disagree")
        if not math.isclose(horizon * (1 - mean), duration, abs_tol=1e-9):
            raise ValueError("Unavailability duration and fraction disagree")
        ax.plot(lags, values, color=colors[fov], marker="o", ms=3.1, lw=1.6)
        bar_ax.bar(index, duration, width=0.58, color=colors[fov])
        bar_ax.text(index, duration + 0.055, f"{duration:.2f} s", ha="center", va="bottom", fontsize=9.3, color=colors[fov], weight="bold")
        audit_rows.append({"fov_deg": fov, "mean_visible_fraction": mean, "mean_unavailable_time_s": duration, "sample_count": len(values)})
    ax.set_xlim(min(common_lags) - 0.03, 0.02)
    ax.set_xticks([-2, -1.5, -1, -0.5, 0])
    ax.axvline(0, color=COLORS["muted"], ls="--", lw=0.9)
    ax.set_xlabel("Time relative to minimum recorded separation (s)", fontsize=8.4, labelpad=7)
    ax.set_ylabel("Fraction with visible partner", fontsize=8.5, labelpad=5)
    bar_ax.set_xlim(-0.65, 1.65)
    bar_ax.set_ylim(0, 2)
    bar_ax.set_yticks([0, 0.5, 1, 1.5, 2])
    bar_ax.set_xticks([0, 1], ["Baseline\n120°", "Sensing change\n360°"])
    bar_ax.set_ylabel("Mean unavailable time (s)", fontsize=8.3, labelpad=5)
    fig.text(0.10 / width, 0.13 / height, f"{next(iter(n_perspectives))} ordered perspectives / {next(iter(n_pairs))} encounter pairs; {len(common_lags)} pre-landmark samples per perspective.", fontsize=8.2, color=COLORS["muted"])
    return finish(fig, output / "temporal", [curve_path, summary_path], {"n_ordered_perspectives": next(iter(n_perspectives)), "n_unordered_pairs": next(iter(n_pairs)), "summaries": audit_rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_directory", type=Path)
    parser.add_argument("--output-directory", type=Path, default=ROOT / "figures/tits")
    parser.add_argument("--temporal-directory", type=Path,
                        help="directory whose temporal/ CSVs feed the temporal figure (default: analysis_directory); "
                             "the manuscript figure uses the ray-cast output of compute_raycast_objectives.py")
    args = parser.parse_args()
    print(json.dumps([sensitivity(args.analysis_directory, args.output_directory),
                      temporal(args.temporal_directory or args.analysis_directory, args.output_directory)], indent=2))


if __name__ == "__main__":
    main()
