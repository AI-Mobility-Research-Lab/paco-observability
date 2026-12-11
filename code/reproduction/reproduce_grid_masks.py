#!/usr/bin/env python3
"""Reconstruct full-record grid footprint/clearance masks; keep per-frame masks private.

This independently reconstructs the manuscript's fixed hypothetical grid. It
characterizes an existing approximation and does not alter the primary sweeps.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np
import pandas as pd

CANONICAL_FRAMES = 40793
LANES = [
    ('north', 7., 35., 7., 8., -math.pi / 2),
    ('south', 8., -15., 8., 8., math.pi / 2),
    ('east', 35., 8., 8., 8., math.pi),
    ('west', -20., 8., 8., 8., 0.),
]


def point_inside_boxes(sx, sy, x, y, c, s, hx, hy):
    """Strict oriented-box interior, using the sensor location (not ego center)."""
    dx = sx - x
    dy = sy - y
    return (np.abs(c * dx + s * dy) < hx) & (np.abs(-s * dx + c * dy) < hy)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tracks', type=Path, required=True)
    ap.add_argument('--private-out-dir', type=Path, required=True,
                    help='External private directory for frame/ego-specific mask records.')
    ap.add_argument('--out-dir', type=Path, required=True,
                    help='External directory for aggregate summary JSON.')
    args = ap.parse_args()
    source = args.tracks.expanduser().resolve(strict=True)
    package = Path(__file__).resolve().parents[2]
    outputs = [args.private_out_dir.expanduser().resolve(), args.out_dir.expanduser().resolve()]
    for path in outputs:
        if path == package or package in path.parents:
            ap.error('All output directories must be outside the extracted software package')
    private_output, output = outputs
    if private_output == output:
        ap.error('Use separate private mask and aggregate output directories')
    tracks = pd.read_parquet(source)
    all_frames = np.sort(tracks.frame_idx.unique())
    if len(all_frames) != CANONICAL_FRAMES:
        ap.error('This canonical recipe requires all 40,793 frames with detections')
    g = tracks[tracks.class_name.str.lower().isin(['car', 'truck'])]
    x = g.bbox_center_x.to_numpy()
    y = g.bbox_center_y.to_numpy()
    c = np.cos(g.bbox_yaw.to_numpy())
    s = np.sin(g.bbox_yaw.to_numpy())
    hx = g.bbox_dx.to_numpy() / 2
    hy = g.bbox_dy.to_numpy() / 2
    idx = np.searchsorted(all_frames, g.frame_idx.to_numpy())
    rows = []
    total = total_keep = inside_keep = 0
    mask_rows = []
    for name, x0, y0, x1, y1, heading in LANES:
        for i in range(15):
            a = i / 14
            ex = x0 + a * (x1 - x0)
            ey = y0 + a * (y1 - y0)
            sx = ex + 1.5 * math.cos(heading)
            sy = ey + 1.5 * math.sin(heading)
            inside = point_inside_boxes(sx, sy, x, y, c, s, hx, hy)
            frames = g.loc[inside, 'frame_idx'].nunique()
            total += frames
            nearest = np.full(len(all_frames), np.inf)
            np.minimum.at(nearest, idx, np.hypot(ex - x, ey - y))
            inside_mask = np.zeros(len(all_frames), dtype=bool)
            np.logical_or.at(inside_mask, idx, inside)
            keep = nearest >= 4.
            total_keep += keep.sum()
            inside_keep += (inside_mask & keep).sum()
            mask_rows.append(pd.DataFrame({
                'frame_idx': all_frames, 'approach': name, 'ego_x': ex, 'ego_y': ey,
                'nearest_vehicle_center_distance_m': nearest,
                'sensor_inside_vehicle_box': inside_mask, 'clearance4m_keep': keep,
            }))
            rows.append({
                'approach': name, 'grid_index': i, 'sensor_x': sx, 'sensor_y': sy,
                'frames_with_sensor_in_vehicle_box': int(frames),
                'inside_box_rows': int(inside.sum()),
            })
    summary = {
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'method': 'independent rotation into oriented vehicle-box local coordinates; strict interior; default grid and1.5m forwardoffset',
        'frames_with_detections': int(tracks.frame_idx.nunique()),
        'manuscript_full_record_frames': CANONICAL_FRAMES,
        'grid_configurations': CANONICAL_FRAMES * 60,
        'configurations_with_sensor_inside_at_least_one_vehicle': int(total),
        'fraction': total / (CANONICAL_FRAMES * 60),
        'by_approach': {name: sum(r['frames_with_sensor_in_vehicle_box'] for r in rows
                                 if r['approach'] == name) for name, *_ in LANES},
        'clearance4m_retained': int(total_keep),
        'clearance4m_removed_fraction': 1 - total_keep / (CANONICAL_FRAMES * 60),
        'inside_box_after_clearance4m': int(inside_keep),
        'inside_box_fraction_retained': inside_keep / total_keep,
        'positions': rows,
        'interpretation': 'Characterization of an existing hypothetical-grid approximation, not a new exclusion rule or sensitivity result.',
    }
    private_output.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(mask_rows, ignore_index=True).to_parquet(
        private_output / 'grid_geometry_masks_private.parquet', index=False)
    (output / 'grid_sensor_inside_boxes.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in summary.items() if key != 'positions'}, indent=2))


if __name__ == '__main__':
    main()
