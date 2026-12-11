#!/usr/bin/env python3
"""Render the visibility-model check figure from the two aggregate summaries.

Panel A: infrastructure-complementary fraction of every information objective at the study site
under beam-level ray casting (main model) and under planar shadows (raycast_objectives.json).
Panel B: predicted versus measured onboard visibility for the roadside-labeled road users
of V2X-Real (dataset_validation_v2x-real_all.json).
Every plotted value and interval is read from those files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from generate_tits_framework import COLORS, ROOT, configure

K = 5
RAY = "#7B5EA7"       # ray cast; a hue not used for the attribution categories


def frame(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color=COLORS["line"], labelsize=8.1, pad=3)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["line"])
        ax.spines[side].set_linewidth(0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


ROWS = [("third_party_both", "Third-party conflict\n(both participants)"), ("scene", "Scene-wide"),
        ("third_party_any", "Third-party conflict\n(at least one)"), ("conflict_zone", "Conflict zone"),
        ("temporal_partner", "Temporal partner (2 s)"), ("nearby", "Nearby road users"), ("ego_partner", "Ego conflict partner")]


def draw(objectives_path: Path, dataset_path: Path, stem: Path) -> dict:
    configure()
    objectives = json.loads(objectives_path.read_text())
    data = json.loads(dataset_path.read_text())
    width, height = 7.16, 3.20
    fig = plt.figure(figsize=(width, height))
    ax_a = fig.add_axes((1.50 / width, 0.50 / height, 1.38 / width, 1.81 / height))
    ax_b = fig.add_axes((4.38 / width, 0.50 / height, 2.64 / width, 1.81 / height))
    for x, title, note in ((0.10, "A  What remains for infrastructure", "Study site, 360° onboard; 95% intervals"),
                           (3.76, "B  Predicted vs. measured visibility", "V2X-Real, roadside-labeled road users; 95% intervals")):
        fig.text(x / width, 2.98 / height, title, fontsize=9.4, weight="bold", color=COLORS["ink"])
        fig.text(x / width, 2.78 / height, note, fontsize=8.1, color=COLORS["muted"])

    # ---- Panel A --------------------------------------------------------------------------
    frame(ax_a)
    ax_a.grid(axis="x", color="#E3E9EE", lw=0.65)
    plotted = {}
    comparison = objectives["comparison"]
    if sorted(comparison) != sorted(key for key, _ in ROWS):
        raise ValueError("Unexpected set of information objectives")
    for row, (key, _) in enumerate(ROWS):
        y = -row
        values = {}
        for model, source, filled in (("planar", "planar_main_analysis", False), ("raycast", "raycast", True)):
            e = comparison[key][source]
            v, (lo, hi) = e["infrastructure_complementary"], e["ci95_infrastructure_complementary"]
            if not 0 <= lo <= v <= hi <= 1:
                raise ValueError(f"Inconsistent interval for {key} {model}")
            values[model] = v
            ax_a.plot([lo, hi], [y, y], color=COLORS["infra"], lw=1.3, solid_capstyle="butt", zorder=2)
            ax_a.plot([v], [y], marker="o", ms=5.2, mew=1.2, mec=COLORS["infra"], mfc=COLORS["infra"] if filled else "white", ls="none", zorder=3)
            plotted[f"{key}|{model}"] = v
        ax_a.plot([values["raycast"], values["planar"]], [y, y], color=COLORS["infra"], lw=0.6, alpha=0.55, zorder=1)
        for x, model in ((1.17, "raycast"), (1.45, "planar")):
            ax_a.text(x, y, f"{100 * values[model]:.1f}", transform=ax_a.get_yaxis_transform(), ha="center", va="center", fontsize=8.4,
                      color=COLORS["ink"], weight="bold" if model == "raycast" else "normal", clip_on=False)
    for x, label in ((1.17, "Ray\ncast"), (1.45, "Planar\nshadows")):
        ax_a.text(x, 0.72, label, transform=ax_a.get_yaxis_transform(), ha="center", va="bottom", fontsize=8.1, color=COLORS["muted"], linespacing=1.05, clip_on=False)
    ax_a.set_yticks([-i for i in range(len(ROWS))])
    ax_a.set_yticklabels([label for _, label in ROWS], fontsize=8.1)
    ax_a.set_ylim(-len(ROWS) + 0.45, 0.55)
    ax_a.set_xlim(0, 0.6)
    ax_a.set_xticks([0, 0.2, 0.4, 0.6])
    ax_a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax_a.set_xlabel("Infrastructure-complementary fraction", fontsize=8.5, labelpad=3)
    ax_a.legend(handles=[Line2D([], [], marker="o", ms=5.2, mew=1.2, mec=COLORS["infra"], mfc=COLORS["infra"], ls="none", label="Ray cast (main model)"),
                         Line2D([], [], marker="o", ms=5.2, mew=1.2, mec=COLORS["infra"], mfc="white", ls="none", label="Planar shadows")],
                loc="lower left", bbox_to_anchor=(-1.06, 1.015), ncol=1, frameon=False, fontsize=8.1, handletextpad=0.2,
                borderaxespad=0.0, labelspacing=0.3)

    # ---- Panel B --------------------------------------------------------------------------
    series = [(f"measured_k>={K}", "Measured", COLORS["ink"], "D", 5.4),
              ("planar_rule", "Planar shadows", COLORS["base"], "o", 5.0),
              ("vertical_check", "Vertical check", COLORS["onboard"], "s", 4.8),
              (f"raycast_all_blockers_k>={K}", "Ray cast", RAY, "^", 5.4)]
    caps = (35, 50, 75)
    frame(ax_b)
    ax_b.grid(axis="y", color="#E3E9EE", lw=0.65)
    handles = []
    for j, (key, label, color, marker, size) in enumerate(series):
        dx = (j - 1.5) * 0.17
        for i, cap in enumerate(caps):
            e = data["results"]["intervals_95"][f"roadside_labelled|fov360|range<={cap}"][key]
            v, (lo, hi) = e["visible"], e["ci95"]
            if not 0 <= lo <= v <= hi <= 1:
                raise ValueError(f"Inconsistent interval for {key} at {cap} m")
            ax_b.plot([i + dx, i + dx], [lo, hi], color=color, lw=1.3, solid_capstyle="butt")
            ax_b.plot([i + dx], [v], marker=marker, ms=size, color=color, ls="none")
            plotted[f"v2x-real|{cap}|{key}"] = v
        handles.append(Line2D([], [], marker=marker, ms=size, color=color, ls="none", label=label))
    ax_b.set_xlim(-0.55, len(caps) - 0.45)
    ax_b.set_xticks(range(len(caps)))
    ax_b.set_xticklabels([f"within {cap} m" for cap in caps], fontsize=8.1)
    ax_b.set_ylim(0.5, 1.0)
    ax_b.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax_b.set_ylabel("Visible fraction (axis starts at 50%)", fontsize=8.5, labelpad=4)
    ax_b.set_xlabel("Distance from the vehicle LiDAR", fontsize=8.5, labelpad=3)
    ax_b.legend(handles=handles, loc="lower left", frameon=False, fontsize=8.1, handletextpad=0.2,
                borderaxespad=0.1, labelspacing=0.3, ncol=2, columnspacing=1.0)

    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = list(fig.texts)
    for ax in fig.axes:
        artists += list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label]
        artists += list(ax.get_legend().get_texts())
    artists = [t for t in artists if t.get_text() and t.get_visible()]
    overflow = [t.get_text() for t in artists
                if (b := t.get_window_extent(renderer)).x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.x1 or b.y1 > fig.bbox.y1]
    if overflow:
        raise RuntimeError(f"Text exceeds canvas: {overflow}")
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": f"PACO {stem.name}", "Creator": Path(__file__).name,
                                                     "CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    plt.close(fig)
    return {"figure": stem.name, "size_inches": [width, height],
            "minimum_font_pt": min(t.get_fontsize() for t in artists), "canvas_text_overflow": overflow,
            "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (objectives_path, dataset_path)},
            "plotted_values": plotted,
            "output_sha256": {stem.with_suffix(".pdf").name: hashlib.sha256(stem.with_suffix(".pdf").read_bytes()).hexdigest()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--objectives", required=True, type=Path, help="raycast_objectives.json")
    parser.add_argument("--dataset", required=True, type=Path, help="dataset_validation_v2x-real_all.json")
    parser.add_argument("--out", type=Path, default=ROOT / "figures/tits/model_checks", help="output stem")
    args = parser.parse_args()
    audit = draw(args.objectives, args.dataset, args.out)
    args.out.with_name(args.out.name + "_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
