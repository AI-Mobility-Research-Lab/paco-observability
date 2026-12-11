# PACO T-ITS reproduction code

Beam-level ray-cast reproduction of the IEEE Transactions on Intelligent
Transportation Systems manuscript **PACO: A Parametric Assessment Framework
for Cooperative Observability Using Roadside LiDAR** (Bo Shang and Yiqiao Li).

This is the second, distinct reproduction level in this repository. The
`scripts/` directory is the v1.0.0 planar release; `code/` is the T-ITS
revision, in which onboard visibility is decided by a beam-level ray cast.
The two levels do **not** reproduce each other's numbers: the v1.0.0
deposits and scripts use planar shadows, while the T-ITS numbers use the
ray cast. See `code/reproduction/TITS_REPRODUCTION.txt` for denominators,
model scope, and the exact validation commands.

## Layout

```text
code/
  reproduction/   T-ITS entry points (screening, attribution, uncertainty,
                  table builders, run_tits.sh) — see TITS_REPRODUCTION.txt
  simulation/     Analysis engines and figure generators used by the above
  tests/          Geometry / attribution unit tests (no data needed)
  requirements-tits.txt                 Main analysis (Python 3.13 used)
  requirements-tits-model-checks.txt    Ray-cast model checks (Python 3.12,
                                        adds Open3D)
```

The file set is the allowlist of the author's release builder
(`build_tits_release.py` in the Overleaf source, not synced here): 17
reproduction files, 18 simulation files, 3 test files, copied verbatim.
Auxiliary scripts that are not entry points of the T-ITS recipe
(`aggregate_fullscene.py`, `reproduce_sensitivity.py`, etc.) are not
included.

## Install

```bash
python -m venv .venv-tits
source .venv-tits/bin/activate
python -m pip install -r code/requirements-tits.txt
# Ray-cast model checks only:
python -m pip install -r code/requirements-tits-model-checks.txt
```

## Validate without private inputs

```bash
python code/tests/test_nested_information.py
python code/tests/test_fov_geometry_independent.py --output-dir /tmp/paco-geometry-tests
python code/simulation/compute_behavioral_observability.py --self-test
python code/simulation/compute_raycast_visibility.py --self-test
python code/simulation/validate_rule_on_v2x_dataset.py --self-test
```

## Recompute the empirical results (authorized inputs only)

The trajectory inputs are governed by the companion data release and are
**not** in this repository. Obtain the institutionally authorized
`tracks.parquet` (481,902 detections, 40,793 frames, 6,782 track IDs;
contact Prof. Li, yli4@ccny.cuny.edu — full release requires CUNY
approval), then:

```bash
python code/reproduction/screen_candidates.py \
  --tracks /private/tracks.parquet --out /private/candidates_full_record.parquet
bash code/reproduction/run_tits.sh \
  /private/tracks.parquet /private/candidates_full_record.parquet \
  /external/results 12 1 40795
```

Outputs must be outside the source checkout. The recipe creates
intermediate per-frame and encounter-level working tables; do not add
those to a public release. Then the ray-cast main model (needs Open3D,
see `TITS_REPRODUCTION.txt` for the exact `compute_raycast_objectives.py`
grid / partner / summarize / sweep commands and the
`build_tits_raycast_tables.py` invocation).

## Notes and limits

- Some simulation files keep legacy `/home/aimob/...` paths as CLI
  defaults for the original workstation. They are inert defaults: every
  T-ITS entry point takes `--tracks` / `--candidates` / `--out-dir`
  arguments, and the recipe above always passes explicit paths.
- The 6001–8000 candidate table reproduces the original 5,985-row table
  key for key (`screen_candidates.py --compare`); the full-record table
  (161,723 pair-frame rows, frames 2–40794) is generated, not deposited.
- Bootstrap intervals describe temporal sampling variability within one
  68-minute recording at one intersection. They exclude site-to-site
  variation, detection/tracking error, and visibility-model error.
