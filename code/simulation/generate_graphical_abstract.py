#!/usr/bin/env python3
"""Graphical abstract: PACO pipeline ribbon (BEV thumbnails) + real-data panels.

Header ribbon: input, five PACO processing stages, and output carry bird's-eye
thumbnail mini-illustration above its label (same visual language as the main
schematic panels). Below: a real roadside-LiDAR frame feeding three observability
panels (120 deg ADAS, 360 deg AV, +V2I cooperative). Conceptual schematic, not a
data plot.

Asset: lidar_real_frame.png (same directory).
Run:   python code/simulation/generate_graphical_abstract.py   (writes figures/partc/graphical_abstract.{pdf,png})
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import (Wedge, Circle, FancyBboxPatch, Rectangle,
                                FancyArrowPatch, Polygon)
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.usetex": False,
    "savefig.dpi": 600,
})

# ---- palette (copied from generate_graphical_abstract.py) ----
C_OBS = "#009E73"
C_OCC = "#D55E00"
C_OUT = "#C0C0C0"
C_EGO = "#0072B2"
C_COV = "#56B4E9"
C_RSU = "#7B3294"
ROAD = "#ECECEC"

C_IN = "#E0E0E0"
C_OUTPUT = "#F4C36B"
STAGE_COLORS = ["#CFE3F2", "#BFE0DA", "#C9DEC4", "#F3D0B6", "#E8CEE2"]
INK = "#222222"

LIDAR_IMG = Path(__file__).resolve().parent / "lidar_real_frame.png"

# ---- main-panel schematic geometry (copied) ----
EGO = (0.5, -0.7)
COV_R = 2.9
TRUCK = (0.5, 0.7)
U = {
    "n_left":  (-0.5, 1.9),
    "n_near":  (-0.5, 0.5),
    "n_occ":   (0.5, 2.0),
    "e_far":   (3.5, 0.5),
    "w":       (-2.2, -0.45),
    "s":       (0.5, -2.7),
}
ORDER = ["n_left", "n_near", "n_occ", "e_far", "w", "s"]


# =====================================================================
# Main schematic panels (copied from generate_graphical_abstract.py)
# =====================================================================
def draw_base(ax):
    ax.add_patch(Rectangle((-1.0, -3.6), 2.0, 7.2, facecolor=ROAD, edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((-3.6, -1.0), 7.2, 2.0, facecolor=ROAD, edgecolor="none", zorder=0))
    ax.add_patch(FancyBboxPatch((EGO[0] - 0.26, EGO[1] - 0.46), 0.52, 0.92,
                 boxstyle="round,pad=0.02", facecolor=C_EGO, edgecolor="black",
                 linewidth=0.5, zorder=5))
    ax.set_xlim(-4.05, 4.05)
    ax.set_ylim(-3.8, 4.0)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_users(ax, colors, truck=True):
    if truck:
        ax.add_patch(FancyBboxPatch((TRUCK[0] - 0.37, TRUCK[1] - 0.66), 0.74, 1.32,
                     boxstyle="round,pad=0.02", facecolor="#8A8A8A", edgecolor="black",
                     linewidth=0.3, zorder=4))
    for k, c in zip(ORDER, colors):
        x, y = U[k]
        ax.scatter([x], [y], s=28, c=c, edgecolors="black", linewidths=0.5, zorder=6)


def panel_120(ax):
    draw_base(ax)
    ax.add_patch(Wedge(EGO, COV_R, 30, 150, facecolor=C_COV, alpha=0.30, edgecolor="none", zorder=1))
    draw_users(ax, [C_OBS, C_OBS, C_OCC, C_OUT, C_OUT, C_OUT])
    ax.set_title("120° forward\n(ADAS)", fontsize=9.5, pad=7, linespacing=1.25)


def panel_360(ax):
    draw_base(ax)
    ax.add_patch(Circle(EGO, COV_R, facecolor=C_COV, alpha=0.30, edgecolor="none", zorder=1))
    draw_users(ax, [C_OBS, C_OBS, C_OCC, C_OUT, C_OBS, C_OBS])
    ax.set_title("360° surround\n(AV)", fontsize=9.5, pad=7, linespacing=1.25)


def panel_v2i(ax):
    draw_base(ax)
    ax.add_patch(Circle(EGO, COV_R, facecolor=C_COV, alpha=0.22, edgecolor="none", zorder=1))
    rsu = (2.85, 2.7)
    for k in ("n_occ", "e_far"):
        ax.add_patch(FancyArrowPatch(rsu, U[k], arrowstyle="-", color=C_RSU, lw=0.9,
                     linestyle=(0, (2, 2)), alpha=0.85, zorder=2))
    ax.scatter([rsu[0]], [rsu[1]], marker="*", s=100, c=C_RSU, edgecolors="black",
               linewidths=0.4, zorder=7)
    ax.text(rsu[0], rsu[1] + 0.55, "RSU", ha="center", fontsize=8.7, color=C_RSU, fontweight="bold")
    draw_users(ax, [C_OBS] * 6)
    ax.set_title("Idealized V2I\ncooperative", fontsize=9.5, pad=7, linespacing=1.25)


def lidar_panel(ax):
    # Preserve the source frame; replace its baked-in, tiny ego annotation
    # at rendering time with a vector label readable at manuscript scale.
    ax.imshow(mpimg.imread(str(LIDAR_IMG)))
    ax.add_patch(Rectangle((184, 292), 40, 23, facecolor="white",
                           edgecolor="none", zorder=2))
    ax.annotate("Ego", xy=(180, 314), xytext=(295, 235), fontsize=8.7,
                ha="center", va="center", color="#B3261E",
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"},
                arrowprops={"arrowstyle": "-", "color": "#B3261E", "lw": 0.65},
                zorder=3)
    ax.axis("off")
    ax.set_title("Real roadside\nLiDAR scene", fontsize=9.5, pad=7, linespacing=1.25)


# =====================================================================
# Ribbon thumbnails  (bird's-eye mini-illustrations, drawn in a local
# [0,1]x[0,1] coordinate box; reuse the main-panel palette)
# =====================================================================
def _thumb_axes_setup(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")


def _mini_roads(ax, lw=7.5, color=ROAD):
    """Cross-roads bands (bird's-eye) filling the thumbnail."""
    ax.plot([0.5, 0.5], [0.06, 0.94], color=color, lw=lw, solid_capstyle="round", zorder=0)
    ax.plot([0.06, 0.94], [0.5, 0.5], color=color, lw=lw, solid_capstyle="round", zorder=0)


def _mini_ego(ax, cx, cy, w=0.12, h=0.20, color=C_EGO, z=5):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                 boxstyle="round,pad=0.005", facecolor=color, edgecolor="black",
                 linewidth=0.4, zorder=z))


def thumb_lidar(ax):
    """A LiDAR node (dot) at the intersection of cross-roads."""
    _thumb_axes_setup(ax)
    _mini_roads(ax)
    # concentric scan rings
    for r, a in ((0.34, 0.18), (0.24, 0.30), (0.14, 0.5)):
        ax.add_patch(Circle((0.5, 0.5), r, facecolor="none", edgecolor=C_RSU,
                     lw=0.7, alpha=a, zorder=2))
    ax.scatter([0.5], [0.5], marker="o", s=70, c=C_RSU, edgecolors="black",
               linewidths=0.4, zorder=6)


def thumb_ego(ax):
    """An ego car sitting in a lane."""
    _thumb_axes_setup(ax)
    _mini_roads(ax)
    _mini_ego(ax, 0.5, 0.40)


def thumb_coverage(ax):
    """Ego with a shaded forward sensing wedge."""
    _thumb_axes_setup(ax)
    _mini_roads(ax)
    ax.add_patch(Wedge((0.5, 0.40), 0.42, 55, 125, facecolor=C_COV, alpha=0.45,
                 edgecolor="none", zorder=1))
    _mini_ego(ax, 0.5, 0.40)


def thumb_occlusion(ax):
    """Wedge + grey blocker + a faded hidden dot behind it."""
    _thumb_axes_setup(ax)
    _mini_roads(ax)
    ax.add_patch(Wedge((0.5, 0.34), 0.50, 55, 125, facecolor=C_COV, alpha=0.32,
                 edgecolor="none", zorder=1))
    # grey blocker
    ax.add_patch(FancyBboxPatch((0.40, 0.55), 0.20, 0.12,
                 boxstyle="round,pad=0.004", facecolor="#8A8A8A",
                 edgecolor="black", linewidth=0.3, zorder=4))
    # hidden (occluded) dot behind blocker
    ax.scatter([0.5], [0.80], s=55, c=C_OCC, edgecolors="black",
               linewidths=0.4, alpha=0.40, zorder=3)
    _mini_ego(ax, 0.5, 0.30)


def thumb_v2i(ax):
    """Coverage circle + purple RSU star."""
    _thumb_axes_setup(ax)
    _mini_roads(ax)
    ax.add_patch(Circle((0.5, 0.44), 0.34, facecolor=C_COV, alpha=0.30,
                 edgecolor="none", zorder=1))
    _mini_ego(ax, 0.5, 0.44)
    rsu = (0.80, 0.80)
    ax.add_patch(FancyArrowPatch(rsu, (0.5, 0.44), arrowstyle="-", color=C_RSU,
                 lw=0.7, linestyle=(0, (2, 2)), alpha=0.85, zorder=2))
    ax.scatter([rsu[0]], [rsu[1]], marker="*", s=150, c=C_RSU,
               edgecolors="black", linewidths=0.4, zorder=6)


def thumb_metrics(ax):
    """Three ascending bars (multi-scope metrics)."""
    _thumb_axes_setup(ax)
    bx = [0.24, 0.50, 0.76]
    bh = [0.30, 0.50, 0.74]
    bc = [C_OCC, C_COV, C_OBS]
    bw = 0.16
    ax.plot([0.10, 0.90], [0.12, 0.12], color="#888", lw=0.8, zorder=1)  # baseline
    for x, h, c in zip(bx, bh, bc):
        ax.add_patch(Rectangle((x - bw / 2, 0.12), bw, h, facecolor=c,
                     edgecolor="black", linewidth=0.4, zorder=3))


def thumb_observability(ax):
    """A filled ring / gauge (observability)."""
    _thumb_axes_setup(ax)
    # track
    ax.add_patch(Wedge((0.5, 0.5), 0.40, 0, 360, width=0.12,
                 facecolor="#DADADA", edgecolor="none", zorder=1))
    # filled arc (~80%), start at top going clockwise
    ax.add_patch(Wedge((0.5, 0.5), 0.40, 90 - 290, 90, width=0.12,
                 facecolor=C_OBS, edgecolor="none", zorder=2))
    ax.scatter([0.5], [0.5], s=10, c=INK, zorder=3)


# =====================================================================
# Ribbon: stage chips with thumbnails above their labels
# =====================================================================
def draw_ribbon(fig, ax, thumb_renderers):
    """Seven compact cards, with labels sized for a 451 pt manuscript width.

    Input and output flank the five processing stages. Deliberately omit
    redundant stage numbers: they consumed space but carried no method detail.
    """
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")
    chips = ["Roadside\nLiDAR", "Ego\nplacement", "Sensor\ncoverage", "Occlusion",
             "Cooperative\n(V2I)", "Multi-scope\nmetrics", "Observability"]
    colors = [C_IN] + STAGE_COLORS + [C_OUTPUT]
    n = len(chips)
    margin, gap = 0.5, 1.2
    cw = (100 - 2 * margin - gap * (n - 1)) / n
    chip_y0, chip_h = 0.5, 9.0
    pos_ax = ax.get_position()

    def data_to_fig(xd, yd):
        return (pos_ax.x0 + xd / 100 * pos_ax.width,
                pos_ax.y0 + yd / 10 * pos_ax.height)

    for i, (label, color, render) in enumerate(zip(chips, colors, thumb_renderers)):
        x0 = margin + i * (cw + gap)
        ax.add_patch(FancyBboxPatch((x0, chip_y0), cw, chip_h,
                     boxstyle="round,pad=0.07,rounding_size=0.35",
                     facecolor=color, edgecolor="#A6ABB1", linewidth=0.55, zorder=2))
        ax.text(x0 + cw / 2, chip_y0 + 2.10, label,
                ha="center", va="center", fontsize=8.5, linespacing=1.15,
                color=INK, zorder=4)
        tx0, ty0, tw, th = x0 + cw * 0.22, chip_y0 + 4.5, cw * 0.56, 3.8
        fx0, fy0 = data_to_fig(tx0, ty0)
        fx1, fy1 = data_to_fig(tx0 + tw, ty0 + th)
        tax = fig.add_axes([fx0, fy0, fx1 - fx0, fy1 - fy0], zorder=5)
        render(tax)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x0 + cw + 0.12, chip_y0 + chip_h / 2),
                         (x0 + cw + gap - 0.12, chip_y0 + chip_h / 2),
                         arrowstyle="-|>", mutation_scale=5, color="#69717A",
                         lw=0.65, zorder=3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/partc/graphical_abstract")
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "submission/review_sources/final_2026-10-22")
    a = ap.parse_args()
    values = [json.loads((a.data_dir / f"{name}_summary.json").read_text())["intersection_wide_visibility"] for name in ("forward", "surround")]
    labels = [f"{v:.2f}" for v in values] + ["1.00"]

    # The PDF has a fixed 6.5-inch canvas, so typography can be verified
    # directly at the manuscript's approximately 451 pt inclusion width.
    # Avoid tight cropping: its changing MediaBox silently rescales all text.
    fig = plt.figure(figsize=(6.5, 4.2), facecolor="white")
    fig.text(0.5, 0.963, "PACO", ha="center", va="center",
             fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.5, 0.912, "Parametric Assessment of Cooperative Observability",
             ha="center", va="center", fontsize=10, color=INK)

    ax_rib = fig.add_axes([0.015, 0.66, 0.97, 0.20])
    draw_ribbon(fig, ax_rib, [thumb_lidar, thumb_ego, thumb_coverage, thumb_occlusion,
                            thumb_v2i, thumb_metrics, thumb_observability])

    # Reference image and configurations share a fixed vertical drawing band.
    # Equal panel widths and multiline headings prevent lateral collisions.
    lefts = [0.024, 0.275, 0.517, 0.759]
    widths = [0.225, 0.217, 0.217, 0.217]
    axes = [fig.add_axes([x, 0.245, w, 0.295]) for x, w in zip(lefts, widths)]
    lidar_panel(axes[0])
    panel_120(axes[1])
    panel_360(axes[2])
    panel_v2i(axes[3])

    # Figure-coordinate labels remain aligned despite the real image's
    # different aspect ratio. The V2I value is explicitly an assumed ceiling.
    x_centers = [x + w / 2 for x, w in zip(lefts, widths)]
    fig.text(x_centers[0], 0.208, "Ouster OS-1-128", ha="center", va="center",
             fontsize=8.7, color=INK)
    fig.text(x_centers[0], 0.159, "40,793 frames", ha="center", va="center",
             fontsize=8.7, color=INK)
    for x, value in zip(x_centers[1:], labels):
        fig.text(x, 0.212, value, ha="center", va="center", fontsize=13,
                 fontweight="bold", color=INK)
    for x, note in zip(x_centers[1:], ["observability", "observability", "assumed ceiling"]):
        fig.text(x, 0.160, note, ha="center", va="center", fontsize=8.7, color=INK)

    leg = [Line2D([0], [0], marker="o", color="none", markerfacecolor=color,
                  markeredgecolor="black", markeredgewidth=0.45, markersize=5,
                  label=label) for color, label in
           [(C_OBS, "Observed"), (C_OCC, "Occluded"), (C_OUT, "Out of view")]]
    leg += [Line2D([0], [0], marker="s", color="none", markerfacecolor=color,
                   markeredgecolor="black", markeredgewidth=0.45, markersize=6.5,
                   label=label) for color, label in
            [(C_EGO, "Ego vehicle"), ("#8A8A8A", "Blocker (truck)")]]
    fig.legend(handles=leg, loc="lower center", ncol=5, fontsize=8.8,
               frameon=False, bbox_to_anchor=(0.5, 0.023),
               handlelength=0.8, handletextpad=0.45, columnspacing=1.5)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        fig.savefig(f"{a.out}.{fmt}", dpi=600, facecolor="white")
    plt.close(fig)
    print("saved", a.out)


if __name__ == "__main__":
    main()
