"""Path-only CLI support for portable reproduction; contains no scientific logic."""
from pathlib import Path
import argparse


def parser(description, *, candidates=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--tracks', type=Path, required=True, help='Authorized full tracks.parquet input.')
    if candidates:
        p.add_argument('--near-misses', type=Path, required=True, help='Distance-or-CPA candidate table from screen_candidates.py.')
    p.add_argument('--out-dir', type=Path, required=True, help='Reproduction output directory outside the extracted software package.')
    p.add_argument('--source-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'simulation', help='Corrected analysis modules; defaults to sibling code/simulation.')
    p.add_argument('--n-procs', type=int, default=4, help='Worker count where used; does not change the selected sample.')
    return p


def prepare(args):
    args.tracks = args.tracks.expanduser().resolve(strict=True)
    if hasattr(args, 'near_misses'):
        args.near_misses = args.near_misses.expanduser().resolve(strict=True)
    args.source_dir = args.source_dir.expanduser().resolve(strict=True)
    args.out_dir = args.out_dir.expanduser().resolve()
    package_root = Path(__file__).resolve().parents[2]
    if args.out_dir == package_root or package_root in args.out_dir.parents:
        raise ValueError('--out-dir must be outside the extracted software package')
    if args.n_procs < 1:
        raise ValueError('--n-procs must be positive')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    return args
