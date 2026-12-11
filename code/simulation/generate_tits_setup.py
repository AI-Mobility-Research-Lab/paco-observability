#!/usr/bin/env python3
"""Render a compact manuscript figure from verified existing assets.

No experiment or detector is run. The only measured frame read is 000001.bin.
The photo is included unchanged, retaining its pre-existing privacy blur.
The NPJ schematic functions are reused with journal-appropriate typography.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

EXPECTED_FRAME_SHA256 = '2f39b51125f47b89f9df77a9d969e04f8ea1cc19d48a6dfe4cda48d5dd256fa2'
CAPTION = (
    'Study sensing setup and example data. (a) Roadside Ouster deployment. '
    '(b) Example unannotated points from the canonical source recording after alignment and cropping. '
    '(c,d) Forward 120-degree and surround 360-degree coverage at equal range. '
    'Blue and gray vehicles denote the ego and blocker; colored points denote targets. '
    'The bottom row summarizes the sensing-to-observability workflow.'
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def heading(fig, x, label):
    fig.text(x, .955, label, fontsize=8.8, weight='bold', ha='left', va='top')


def setup_panel(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.imshow(Image.open(PHOTO))
    ax.set_axis_off()
    ax.annotate('Ouster\nOS-1-128', xy=(1210, 610), xytext=(2580, 340),
                fontsize=8.0, ha='center', va='center', color='white',
                bbox=dict(boxstyle='round,pad=0.25', fc='#183c55', ec='none', alpha=.95),
                arrowprops=dict(arrowstyle='->', lw=1.2, color='white'),
                zorder=10)
    return ax


def raw_panel(fig, bounds, points):
    ax = fig.add_axes(bounds)
    # Equal-scale x/y view; limits are a display crop, not a data transformation.
    ax.scatter(points[:, 0], points[:, 1], s=.095, c='#111111',
               edgecolors='none', rasterized=True)
    ax.set(xlim=(-35, 45), ylim=(-15, 45), aspect='equal',
           xlabel='Aligned x (m)', ylabel='Aligned y (m)')
    ax.set_xticks([-20, 0, 20, 40])
    ax.set_yticks([0, 20, 40])
    ax.tick_params(labelsize=7, length=2.5, pad=1.5)
    ax.xaxis.label.set_size(7.8)
    ax.yaxis.label.set_size(7.8)
    ax.xaxis.labelpad=1
    ax.yaxis.labelpad=1
    ax.grid(False)
    return ax


def sensing_panel(fig, bounds, surround):
    ax = fig.add_axes(bounds)
    (npj.panel_360 if surround else npj.panel_120)(ax)
    ax.set_title('')
    # Schematic arrows identify the ego and forward direction, without claiming
    # that these road-user positions or dimensions are measured observations.
    ax.annotate('', xy=(npj.EGO[0], npj.EGO[1] + .30),
                xytext=(npj.EGO[0], npj.EGO[1] - .28),
                arrowprops=dict(arrowstyle='-|>', lw=.75, color='white'), zorder=10)
    ax.text(npj.EGO[0] + .43, npj.EGO[1] - .35, 'ego', fontsize=8,
            color=npj.C_EGO, ha='left', va='center')
    return ax


def pipeline(fig, y=.06):
    ax = fig.add_axes([.012, y, .976, .17])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    labels = ['Roadside\nLiDAR', 'Detection, tracking\nand review',
              'Ego and sensor\nconfiguration', 'Occlusion\ntest',
              'Multi-scope\nobservability']
    widths = [.136, .205, .205, .16, .19]
    gap = (1 - sum(widths)) / 4
    x = 0
    for i, (label, width) in enumerate(zip(labels, widths)):
        ax.add_patch(FancyBboxPatch((x, .02), width, .96,
                    boxstyle='round,pad=0,rounding_size=.018',
                    facecolor=['#e4edf3', '#e4edf3', '#eef0ea', '#eef0ea', '#f8ead3'][i],
                    edgecolor='#909ca7', lw=.55))
        ax.text(x + width / 2, .5, label, fontsize=8.0,
                ha='center', va='center', linespacing=1.22)
        if i < len(labels) - 1:
            ax.add_patch(FancyArrowPatch((x+width+.002, .5), (x+width+gap-.002, .5),
                         arrowstyle='-|>', mutation_scale=6, color='#475866', lw=.7))
        x += width + gap


def main():
    global OUT, PHOTO, NPJ, FRAME, npj
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True,
                        help='Manuscript source root containing figures/ and code/simulation/.')
    parser.add_argument('--frame', type=Path, required=True,
                        help='External aligned study frame 000001.bin; NOT bundled with the software archive.')
    parser.add_argument('--out', type=Path, required=True, help='Output directory.')
    parser.add_argument('--photo', type=Path, help='Optional explicit path to the original blurred collection photo.')
    parser.add_argument('--manifest', type=Path,
                        help='Optional original run manifest for independent metadata checking.')
    args = parser.parse_args()
    OUT, FRAME = args.out.resolve(), args.frame.resolve()
    PHOTO = (args.photo or args.source / 'figures/IMG_1493_blurred.JPG').resolve()
    NPJ = (args.source / 'code/simulation/generate_graphical_abstract.py').resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if sha(FRAME) != EXPECTED_FRAME_SHA256:
        raise ValueError('The supplied raw frame does not match the documented study frame SHA-256. Do not silently substitute another frame.')
    # These reference values were verified against the original run manifest.
    # No absolute path to the original workstation is required for regeneration.
    manifest = {
        'pcap_path': '20251010_1055_OS-1-128_122512000306.pcap',
        'pcap_sha256': 'd59b6972791f2a65b6aee63d9e3c290684b778de76ace396f78ccd4fd425abff',
        'alignment_mode': 'two_step_json', 'alignment_verified': True,
        'alignment_json_path': 'pointcloud_alignment_transform.json',
        'alignment_json_sha256': 'c768b95134b1b99bd18b25f1cae7310b9007cb37b2b4eef6f14fac0ab99c6735',
    }
    if args.manifest:
        supplied = json.loads(args.manifest.read_text())
        assert manifest['pcap_path'] in supplied['pcap_path']
        assert supplied['alignment_verified'] is True
        assert supplied['parameters']['num_point_features'] == 5
        assert supplied['pcap_sha256'] == manifest['pcap_sha256']
        assert supplied['alignment_json_sha256'] == manifest['alignment_json_sha256']
        manifest = supplied
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('npj_figure_source', NPJ)
    npj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(npj)
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.dpi': 400, 'axes.linewidth': 0.5,
    })
    points = np.fromfile(FRAME, dtype=np.float32).reshape(-1, 5)
    assert len(points) == 81431 and np.isfinite(points).all()
    # A fixed MediaBox preserves the stated typography at full manuscript width.
    fig = plt.figure(figsize=(7.16, 2.65), facecolor='white')
    heading(fig, .012, '(a) Collection setup')
    heading(fig, .307, '(b) Measured LiDAR frame')
    heading(fig, .602, '(c) 120° forward')
    heading(fig, .802, '(d) 360° surround')
    setup_panel(fig, [.012, .363, .277, .53])
    raw_panel(fig, [.335, .375, .251, .51], points)
    sensing_panel(fig, [.594, .36, .196, .55], False)
    sensing_panel(fig, [.796, .36, .196, .55], True)
    fig.text(.15, .310, 'Convent Ave / W 141st St', ha='center', fontsize=7.8)
    fig.text(.738, .345, 'Illustrative geometry; same range', ha='center', fontsize=7.8)
    legend = [Line2D([0], [0], marker='o', color='none', markerfacecolor=c,
                    markeredgecolor='#222222', markeredgewidth=.35, markersize=4,
                    label=t) for c, t in [(npj.C_OBS, 'Visible'),
                    (npj.C_OCC, 'Occluded'), (npj.C_OUT, 'Outside coverage')]]
    fig.legend(handles=legend, loc='center', bbox_to_anchor=(.795, .278),
               frameon=False, ncol=3, fontsize=7.5, handlelength=.7,
               handletextpad=.25, columnspacing=.75)
    pipeline(fig)
    for extension in ('pdf', 'png'):
        fig.savefig(OUT / f'setup_sensing_compact.{extension}', dpi=400, facecolor='white')
    plt.close(fig)

    # A standalone data panel is supplied if the editor prefers two figures.
    fig = plt.figure(figsize=(7.16, 2.70), facecolor='white')
    heading(fig, .012, '(a) Roadside collection setup')
    heading(fig, .534, '(b) Measured LiDAR frame, before detection')
    setup_panel(fig, [.012, .05, .46, .84])
    raw_panel(fig, [.565, .15, .42, .74], points)
    for extension in ('pdf', 'png'):
        fig.savefig(OUT / f'collection_and_raw_frame.{extension}', dpi=400, facecolor='white')
    plt.close(fig)

    count_view = int(((points[:,0] >= -35) & (points[:,0] <= 45) &
                      (points[:,1] >= -15) & (points[:,1] <= 45)).sum())
    provenance = {
        'purpose': 'C01/C02/C17: collection photograph, unannotated measured frame, restored NPJ sensing schematics, compact workflow',
        'photo': {'path': str(PHOTO), 'sha256': sha(PHOTO),
                  'treatment': 'Entire existing blurred photograph embedded unchanged; vector sensor callout added. No generated imagery.'},
        'frame': {'path': str(FRAME), 'sha256': sha(FRAME), 'frame_id': '000001',
                  'points': len(points), 'displayed_points_within_xy_limits': count_view,
                  'format': 'little-endian float32, 5 columns; only x/y used',
                  'source_pcap_from_manifest': manifest['pcap_path'],
                  'source_pcap_sha256_from_manifest': manifest['pcap_sha256'],
                  'alignment': manifest['alignment_mode'],
                  'alignment_verified_in_manifest': manifest['alignment_verified'],
                  'alignment_json': manifest['alignment_json_path'],
                  'alignment_sha256_from_manifest': manifest['alignment_json_sha256'],
                  'treatment': 'Birds-eye projection of measured extracted points, after existing alignment. Display crop x[-35,45], y[-15,45] m. No z filtering, subsampling, detections, cuboids, tracking, simulated points, or re-extraction.'},
        'run_manifest': ({'path': str(args.manifest.resolve()), 'sha256': sha(args.manifest)}
                         if args.manifest else {'checked_against_pinned_reference': True}),
        'npj_schematics': {'path': str(NPJ), 'sha256': sha(NPJ),
                          'reused_functions': ['panel_120','panel_360'],
                          'adaptation': 'Existing NPJ geometry retained. ADAS/AV subtitles and aggregate values omitted. Ego direction arrow and label added. Circles are conceptual road users, not additional observations.'},
        'workflow': 'Condensed from the manuscript and NPJ workflow; illustrative method sequence, no new computation.',
        'compact_figure_inches': [7.16, 2.65],
        'data_only_figure_inches': [7.16, 2.70],
        'minimum_font_at_native_width_pt': 7,
        'scientific_experiments_run': False,
        'raw_data_files_read': [str(FRAME)],
        'raw_frame_bundled_in_software_archive': False,
        'raw_frame_required_for_regeneration': True,
        'lineage_scope': 'RESOURCE_MAP.md identifies this PCAP as the study canonical source recording. The displayed extraction is illustrative; exact frame-to-analysis-trajectory correspondence was not verified because the historical processing run manifest is not locally available.',
        'caption': CAPTION,
    }
    (OUT/'setup_sensing_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    (OUT/'setup_sensing_provenance.txt').write_text(
        'Recommended: setup_sensing_compact.pdf at full text width (7.16 x 2.65 in).\n'
        'This compact figure supports comments C01, C02 and C17 in one placement.\n'
        'Alternative: collection_and_raw_frame.pdf (7.16 x 2.70 in) if the full NPJ figure is restored separately.\n\n'
        'Suggested caption:\n'
        +CAPTION+'\n\n'
        'Important: the frame is an extracted/aligned point-cloud rendering, not a photograph or untouched PCAP packet dump. '
        'The source photo is genuine and retains its existing privacy blur. The schematics are illustrative and carry no result values.\n'
        'Do not label the existing code/simulation/lidar_real_frame.png as raw: RESOURCE_MAP.md identifies human boxes and an ego marker baked into that image.\n\n'
        'The raw frame is an EXTERNAL input and is NOT included in the manuscript or software archive. '
        'The supplied frame must match the SHA-256 below. The static PDF needs no raw input to include in the manuscript.\n\n'
        +json.dumps(provenance,indent=2)+'\n')
    print(json.dumps({'output': str(OUT), 'points': len(points), 'displayed_points': count_view}, indent=2))


if __name__ == '__main__':
    main()
