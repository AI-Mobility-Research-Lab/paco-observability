#!/usr/bin/env bash
# Recompute the T-ITS information-attribution study from authorized private inputs.
# Usage: bash code/reproduction/run_tits.sh TRACKS CANDIDATES OUTPUT_DIR [WORKERS] [FRAME_LO FRAME_HI]
# CANDIDATES is a distance-or-CPA candidate table from screen_candidates.py; FRAME_LO/FRAME_HI
# give the frame interval it covers (default 6001 8000, the originally screened interval;
# the manuscript uses the full record, 1 40795). The PET cross-check always uses frames
# 6001-8000. Outputs must remain outside the source checkout. No data download is performed.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 6 || $# -eq 5 ]]; then
  echo 'Usage: run_tits.sh TRACKS CANDIDATES OUTPUT_DIR [WORKERS] [FRAME_LO FRAME_HI]' >&2
  exit 2
fi
tracks_path=$1
candidates_path=$2
result_dir=$3
workers=${4:-12}
frame_lo=${5:-6001}
frame_hi=${6:-8000}
recipe_dir=$(cd -- "$(dirname -- "$0")" && pwd)
source_dir=$(cd -- "$recipe_dir/../simulation" && pwd)
mkdir -p -- "$result_dir"
python "$recipe_dir/reproduce_tits_attribution.py" --tracks "$tracks_path" --near-misses "$candidates_path" --out-dir "$result_dir" --n-procs "$workers"
for bins in 360 2160; do
  python "$recipe_dir/reproduce_tits_attribution.py" --tracks "$tracks_path" --near-misses "$candidates_path" --out-dir "$result_dir/resolution_$bins" --n-procs "$workers" --sample-only --theta-bins "$bins"
done
python "$source_dir/compute_behavioral_observability.py" --tracks "$tracks_path" --near-misses "$candidates_path" --public-output "$result_dir/temporal" --private-output "$result_dir/private_temporal" --frame-lo "$frame_lo" --frame-hi "$frame_hi"
for mode in vertical confidence; do
  python "$recipe_dir/reproduce_auxiliary.py" "$mode" --tracks "$tracks_path" --out-dir "$result_dir"
done
python "$recipe_dir/reproduce_candidate_partners.py" --tracks "$tracks_path" --near-misses "$candidates_path" --out-dir "$result_dir" --pet-frame-lo 6001 --pet-frame-hi 8000
python "$recipe_dir/reproduce_vehicle_egos.py" --tracks "$tracks_path" --out-dir "$result_dir" --n-procs "$workers"
python "$recipe_dir/reproduce_spatial_variation.py" --tracks "$tracks_path" --out-dir "$result_dir" --n-procs "$workers"
python "$recipe_dir/reproduce_lead_conditions.py" --tracks "$tracks_path" --out-dir "$result_dir"
python "$recipe_dir/reproduce_grid_masks.py" --tracks "$tracks_path" --private-out-dir "$result_dir/private_grid" --out-dir "$result_dir"
python "$recipe_dir/verify_tits_nesting.py" --tracks "$tracks_path" --output "$result_dir/direct_geometry_replay.json"
python "$recipe_dir/build_tits_summary.py" --analysis-dir "$result_dir"
python "$recipe_dir/bootstrap_tits_uncertainty.py" --analysis-dir "$result_dir" --near-misses "$candidates_path"
