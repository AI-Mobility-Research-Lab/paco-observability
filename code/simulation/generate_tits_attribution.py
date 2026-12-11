#!/usr/bin/env python3
"""Plot task-conditioned PACO fractions from a verified analysis JSON.

Expected schema: tasks:[{task_id,label,baseline,upgrade,cooperative,
onboard_recoverable,infrastructure_complementary,unobserved,lost,weighting,...}].
Fractions are raw 0--1 values, not rounded manuscript values. This study plot
requires nested baseline/upgrade sets; a nonzero `lost` is rejected explicitly.
No data, denominator, or confidence interval is fabricated by this renderer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from generate_tits_framework import COLORS, ROOT, configure


FIELDS = ("baseline", "onboard_recoverable", "infrastructure_complementary", "unobserved")
LABELS = ("Baseline onboard", "Gain from onboard sensing change", "Infrastructure-complementary", "Unobserved")
PALETTE = tuple(COLORS[key] for key in ("base", "onboard", "infra", "unobserved"))
SHORT_LABELS = {
    "scene": "Scene-wide",
    "nearby": "Nearby road users",
    "conflict_zone": "Conflict zone",
    "third_party_both": "Third-party conflict\n(both participants)",
    "third_party_any": "Third-party conflict\n(at least one)",
    "ego_partner": "Ego conflict partner",
    "temporal_partner": "Temporal partner\navailability",
}


def load_tasks(path: Path, selected: list[str] | None) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text())
    rows = data["tasks"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input tasks must be a nonempty list")
    ids = [row["task_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task_id in analysis input")
    if selected:
        missing = set(selected) - set(ids)
        if missing:
            raise ValueError(f"Requested tasks missing from input: {sorted(missing)}")
        lookup = {row["task_id"]: row for row in rows}
        rows = [lookup[task_id] for task_id in selected]
    for row in rows:
        task = row["task_id"]
        for key in (*FIELDS, "upgrade", "cooperative", "lost"):
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{task}.{key} is not a numeric fraction")
            if not math.isfinite(value) or not -1e-10 <= value <= 1 + 1e-10:
                raise ValueError(f"{task}.{key} is outside [0, 1]")
        if abs(row["lost"]) > 1e-10:
            raise ValueError(f"{task} has lost baseline observations: report a non-nested comparison separately")
        if not math.isclose(sum(row[key] for key in FIELDS), 1.0, abs_tol=2e-6):
            raise ValueError(f"{task}: four information shares do not sum to one")
        if not math.isclose(row["baseline"] + row["onboard_recoverable"], row["upgrade"], abs_tol=2e-6):
            raise ValueError(f"{task}: upgrade does not equal baseline plus recovery")
        if not math.isclose(row["upgrade"] + row["infrastructure_complementary"], row["cooperative"], abs_tol=2e-6):
            raise ValueError(f"{task}: cooperative does not equal upgrade plus infrastructure increment")
        if not math.isclose(row["cooperative"] + row["unobserved"], 1.0, abs_tol=2e-6):
            raise ValueError(f"{task}: cooperative and unobserved shares are inconsistent")
        if not row.get("weighting"):
            raise ValueError(f"{task}: weighting description is required")
    return data, rows


def draw_attribution(path: Path, output: Path, selected: list[str] | None = None) -> dict:
    data, rows = load_tasks(path, selected)
    configure()
    width, height = 7.16, 1.35 + 0.49 * len(rows)
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((1.53 / width, 0.45 / height, 3.79 / width, (0.49 * len(rows)) / height))
    ax.set(xlim=(0, 1), ylim=(-0.5, len(rows) - 0.5))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#E2E8ED", lw=0.6)
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1], ["0", "25", "50", "75", "100%"])
    ax.tick_params(axis="x", length=3, color=COLORS["line"], labelsize=8.1, pad=3)
    ax.tick_params(axis="y", length=0, pad=10, labelsize=8.5)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["line"])
    ax.spines["bottom"].set_linewidth(0.7)

    display_labels = []
    for index, row in enumerate(rows):
        display_labels.append(SHORT_LABELS.get(row["task_id"], textwrap.fill(row.get("label", row["task_id"]), width=22)))
        left = 0.0
        for key, color in zip(FIELDS, PALETTE):
            value = row[key]
            if value > 0:
                ax.barh(index, value, left=left, height=0.54, color=color, edgecolor="white", linewidth=0.55)
                # Tiny segments use the aligned numerical columns; never force
                # text into a sliver or reduce the declared publication font.
                if key == "baseline" and value >= 0.12:
                    ax.text(left + value / 2, index, f"{100 * value:.1f}", ha="center", va="center", fontsize=8.4, color="white", fontweight="bold")
            left += value
        for x, key, color in ((1.167, "onboard_recoverable", "onboard"), (1.400, "infrastructure_complementary", "infra")):
            ax.text(x, index, f"+{100 * row[key]:.1f}", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=9.3, color=COLORS[color], fontweight="bold", clip_on=False)
    ax.set_yticks(range(len(rows)), display_labels)

    fig.text(0.10 / width, (height - 0.17) / height, "Information attribution by objective", fontsize=10.5, color=COLORS["ink"], weight="bold", va="center")
    fig.legend(
        [Patch(facecolor=color) for color in PALETTE], LABELS,
        loc="upper left", bbox_to_anchor=(0.10 / width, (height - 0.31) / height),
        borderaxespad=0, frameon=False, ncol=4, fontsize=8.1,
        handlelength=1.1, handletextpad=0.4, columnspacing=1.0,
    )
    header_y = (height - 0.73) / height
    fig.text(5.95 / width, header_y, "Onboard gain\n(pp)", ha="center", va="center", fontsize=8.1, color=COLORS["onboard"], linespacing=1.1)
    fig.text(6.84 / width, header_y, "Infra.\n(pp)", ha="center", va="center", fontsize=8.1, color=COLORS["infra"], linespacing=1.1)
    fig.text(0.10 / width, 0.075 / height, "Shares use each objective's reference population and weighting; pp = percentage points.", fontsize=8.1, color=COLORS["muted"], va="center")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), metadata={"Title": "PACO information attribution by objective", "Creator": Path(__file__).name, "CreationDate": None, "ModDate": None})
    fig.savefig(output.with_suffix(".png"), dpi=220)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_artists = list(fig.texts) + list(ax.texts) + list(ax.get_yticklabels()) + list(ax.get_xticklabels())
    for legend in fig.legends:
        text_artists.extend(legend.get_texts())
    overflow = []
    for artist in text_artists:
        bbox = artist.get_window_extent(renderer)
        if bbox.x0 < 0 or bbox.y0 < 0 or bbox.x1 > fig.bbox.x1 or bbox.y1 > fig.bbox.y1:
            overflow.append(artist.get_text())
    audit = {
        "input": str(path.resolve()),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_inches": [width, height],
        "minimum_font_pt": min(artist.get_fontsize() for artist in text_artists),
        "canvas_text_overflow": overflow,
        "tasks": [{key: row[key] for key in ("task_id", *FIELDS, "weighting")} for row in rows],
        "analysis_provenance": data.get("provenance"),
    }
    plt.close(fig)
    if overflow:
        raise RuntimeError(f"Text exceeds canvas: {overflow}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Verified information_attribution.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/tits/attribution")
    parser.add_argument("--tasks", help="Comma-separated task IDs; default: every input task")
    args = parser.parse_args()
    selected = args.tasks.split(",") if args.tasks else None
    print(json.dumps(draw_attribution(args.input, args.output, selected), indent=2))


if __name__ == "__main__":
    main()
