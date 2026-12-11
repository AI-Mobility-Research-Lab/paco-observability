#!/usr/bin/env python3
"""Draw the generalized PACO framework at its final IEEE two-column size.

The geometry is schematic, not a measured result. Set aliases are intentionally
compact: R = mathcal{R}_k, B = mathcal{B}_k, U = mathcal{U}_k,
I = mathcal{I}_k, matching the manuscript frame--pose index k. Unlike an unconditional
three-part diagram, this baseline-first partition also retains the unobserved
reference set. The accompanying caption states the nested/current-study case.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[2]
COLORS = {
    "ink": "#213448",
    "muted": "#536474",
    "line": "#BBC6D0",
    "base": "#365F8C",
    "onboard": "#20877C",
    "infra": "#B77A20",
    "unobserved": "#6D7984",
}


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def draw_framework(output: Path) -> dict:
    configure()
    width, height = 7.16, 4.42
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    text_records = []

    def label(x, y, text, size=9, color="ink", weight="normal", ha="left", va="center"):
        artist = ax.text(
            x, y, text, fontsize=size, color=COLORS.get(color, color),
            fontweight=weight, ha=ha, va=va, linespacing=1.3,
        )
        text_records.append(artist)
        return artist

    def box(x, y, w, h, fill="#F7F9FB", edge="line", accent=None):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.045",
            linewidth=0.75, edgecolor=COLORS.get(edge, edge), facecolor=fill,
        ))
        if accent:
            ax.add_patch(Rectangle(
                (x + 0.045, y + h - 0.035), w - 0.09, 0.035,
                facecolor=COLORS[accent], edgecolor="none",
            ))

    def arrow(start, end, color="muted"):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=8,
            linewidth=0.9, color=COLORS[color], shrinkA=0, shrinkB=0,
        ))

    # A common scene is essential: a new observation source cannot silently
    # introduce objects outside the reference denominator.
    box(0.10, 3.69, 6.96, 0.62)
    label(0.23, 4.12, "A  Common reference scene", 10.4, weight="bold")
    label(3.01, 4.12, r"$R=\mathcal{R}_{k}$", 12)
    label(0.23, 3.88, "Aligned road-user identities, trajectories and ego poses", 9)
    label(6.92, 4.12, "Current study: geometric assessment", 8.2, ha="right")
    label(6.92, 3.88, "Measured onboard returns: model check", 8.2, "muted", ha="right")

    # All configurations share this scene and are evaluated on a common grid.
    centers = [1.21, 3.58, 5.95]
    ax.plot([centers[0], centers[-1]], [3.53, 3.53], color=COLORS["line"], lw=0.9)
    ax.plot([3.58, 3.58], [3.69, 3.53], color=COLORS["line"], lw=0.9)
    for x in centers:
        arrow((x, 3.53), (x, 3.38))

    cards = [
        (0.10, "B  Baseline onboard", r"$B = \mathcal{B}_{k}$", "Configured sensing", "FOV  /  range  /  occlusion", "base", "#F2F6FA"),
        (2.47, "C  Onboard sensing change", r"$U = \mathcal{U}_{k}$", "Re-evaluate the same scene", "Coverage, range or placement", "onboard", "#F0F8F6"),
        (4.84, "D  Infrastructure", r"$I = \mathcal{I}_{k}$", "External observation source", "Availability checked explicitly", "infra", "#FCF7EF"),
    ]
    for x, title, formula, line1, line2, accent, fill in cards:
        box(x, 2.40, 2.22, 0.98, fill=fill, accent=accent)
        label(x + 0.12, 3.18, title, 9.5, weight="bold")
        label(x + 1.11, 2.90, formula, 13.2, accent, ha="center")
        label(x + 1.11, 2.65, line1, 8.6, ha="center")
        label(x + 1.11, 2.51, line2, 8.2, "muted", ha="center")
    arrow((2.32, 2.90), (2.47, 2.90))

    # Residual cause and information source are distinct questions.
    label(3.58, 2.21, r"Residual $R\backslash(B\cup U)$: FOV, range or occlusion may still limit information.", 8.6, "muted", ha="center")
    for x in centers:
        ax.plot([x, x], [2.40, 2.33], color=COLORS["line"], lw=0.9)
    ax.plot([centers[0], centers[-1]], [2.33, 2.33], color=COLORS["line"], lw=0.9)
    arrow((3.58, 2.09), (3.58, 1.97))

    label(0.10, 1.86, "E  Disjoint information attribution", 10, weight="bold")
    label(7.06, 1.86, "Baseline observations retained", 8.2, "muted", ha="right")
    categories = [
        ("Already available\nonboard", r"$B$", "base", "#F2F6FA"),
        ("Newly observable\nonboard", r"$U\,\backslash\, B$", "onboard", "#F0F8F6"),
        ("Infrastructure-\ncomplementary", r"$I\,\backslash\,(B\cup U)$", "infra", "#FCF7EF"),
        ("Still unobserved\nwithin the reference", r"$R\,\backslash\,(B\cup U\cup I)$", "unobserved", "#F5F6F7"),
    ]
    gap = 0.10
    card_width = (6.96 - 3 * gap) / 4
    for index, (title, formula, accent, fill) in enumerate(categories):
        x = 0.10 + index * (card_width + gap)
        box(x, 0.96, card_width, 0.73, fill=fill, accent=accent)
        label(x + card_width / 2, 1.45, title, 8.2, weight="bold", ha="center")
        label(x + card_width / 2, 1.12, formula, 11.0 if index < 3 else 10.2, accent, ha="center")

    # Task predicates act on observable sets after source union, not on the
    # disjoint attribution bins. Do not connect E to F with a causal arrow.
    box(0.10, 0.17, 6.96, 0.62, fill="#F5F7F9")
    label(0.23, 0.60, "F  Evaluate information objectives on observable sets", 9.7, weight="bold")
    label(6.91, 0.60, "Union sources before objective indicators", 8.2, ha="right")
    label(0.23, 0.35, "Scene-wide / local regions", 8.6)
    label(2.77, 0.35, "Third-party conflicts", 8.6)
    label(5.06, 0.35, "Ego conflict partners", 8.6)
    label(0.10, 0.075, r"Study case: $B\subseteq U$ and $I=R$; no unobserved reference objects by construction.", 8.1, "muted")

    output.parent.mkdir(parents=True, exist_ok=True)
    # Fixed canvas (no bbox_inches='tight') keeps the declared final font size.
    metadata = {"Title": "PACO generalized information-attribution framework", "Creator": Path(__file__).name, "CreationDate": None, "ModDate": None}
    fig.savefig(output.with_suffix(".pdf"), metadata=metadata)
    fig.savefig(output.with_suffix(".png"), dpi=220)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    overflow = []
    for artist in text_records:
        extent = artist.get_window_extent(renderer=renderer)
        if extent.x0 < 0 or extent.y0 < 0 or extent.x1 > bounds.x1 or extent.y1 > bounds.y1:
            overflow.append(artist.get_text())
    audit = {
        "size_inches": [width, height],
        "minimum_font_pt": min(artist.get_fontsize() for artist in text_records),
        "canvas_text_overflow": overflow,
        "numeric_results_in_figure": False,
        "set_aliases": {"R": "mathcal{R}_k", "B": "mathcal{B}_k", "U": "mathcal{U}_k", "I": "mathcal{I}_k"},
    }
    plt.close(fig)
    if overflow:
        raise RuntimeError(f"Text exceeds canvas: {overflow}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/tits/framework")
    args = parser.parse_args()
    print(json.dumps(draw_framework(args.output), indent=2))


if __name__ == "__main__":
    main()
