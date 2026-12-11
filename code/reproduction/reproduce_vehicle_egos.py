#!/usr/bin/env python3
"""Portable wrapper for corrected full-record measured-vehicle ego summaries."""
import sys
import json
import time
import multiprocessing as mp
import pandas as pd
from _reproduction_paths import parser, prepare


def main():
    args = prepare(parser(__doc__).parse_args())
    sys.path.insert(0, str(args.source_dir))
    import vehicle_as_ego_sweep as engine
    tracks = pd.read_parquet(args.tracks)
    groups = [(int(frame), group) for frame, group in tracks.groupby('frame_idx')]
    output = {}
    for fov, heading in [(120, 'yaw'), (120, 'inward'), (360, 'yaw')]:
        started = time.monotonic()
        rows = []
        with mp.Pool(args.n_procs, initializer=engine._worker_init,
                     initargs=(engine.SensorConfig(fov_deg=fov), engine.OCCLUDER_CLASSES,
                               engine.EGO_CLASSES, heading)) as pool:
            for result in pool.imap_unordered(engine._worker_frame, groups, chunksize=64):
                rows.extend(result)
        table = pd.DataFrame(rows)
        region = table[table.ego_dist_to_center <= 28]
        inbound = region[region.ego_inbound]
        output[f'{fov}_{heading}'] = {
            'all': engine._summarize(table),
            'within28m': engine._summarize(region),
            'inbound_within28m': engine._summarize(inbound),
            'elapsed_seconds': time.monotonic() - started,
        }
        (args.out_dir / 'vehicle_as_ego.json').write_text(json.dumps(output, indent=2) + '\n')
        print(fov, heading, output[f'{fov}_{heading}'], flush=True)


if __name__ == '__main__':
    main()
