#!/usr/bin/env python3
"""Portable wrapper for corrected candidate-partner visibility and time-gap cross-check."""
import sys
from _reproduction_paths import parser, prepare


def main():
    p = parser(__doc__, candidates=True)
    p.add_argument('--pet-frame-lo', type=int, default=None, help='PET cross-check window start (default: candidate range).')
    p.add_argument('--pet-frame-hi', type=int, default=None, help='PET cross-check window end (default: candidate range).')
    args = prepare(p.parse_args())
    sys.path.insert(0, str(args.source_dir))
    import ego_near_miss_sweep as engine
    engine.TRACKS = args.tracks
    engine.NEAR_MISSES = args.near_misses
    sys.argv = [str(args.source_dir / 'ego_near_miss_sweep.py'), '--with-pet',
                '--heading-mode', 'yaw', '--pet-thresh-s', '5', '--pet-cross-m', '2',
                '--out', str(args.out_dir / 'ego_near_miss_observability.json')]
    for flag, value in (('--pet-frame-lo', args.pet_frame_lo), ('--pet-frame-hi', args.pet_frame_hi)):
        if value is not None:
            sys.argv += [flag, str(value)]
    engine.main()


if __name__ == '__main__':
    main()
