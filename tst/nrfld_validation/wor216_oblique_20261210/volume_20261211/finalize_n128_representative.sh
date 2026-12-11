#!/usr/bin/env bash
# Add the completed single N=128 run without changing the 168-case matrix.
set -euo pipefail
volume_root=${1:-/home/kosuke/simulation/wor216_volume_runs_20261211}
here=$(cd "$(dirname "$0")" && pwd)
base=$(dirname "$here")
report="$here/results"
rep="$here/n128_representative"
raw="$volume_root/xd_archived_runs/m1_1_1_l1_1p75_1p75_s1_n128_smr_on_retry1"
mkdir -p "$rep"
python3 "$base/analyze_rotation.py" --runs "$raw" --out "$rep" \
  > "$rep/analyze.log"
printf '%s\n' 'orbit,kind,root_n,max_rotated_field_difference' \
  > "$rep/orbit_summary.csv"
python3 "$here/summarize_volume.py" --summary "$rep/summary.csv" \
  --orbits "$rep/orbit_summary.csv" --out "$rep" > "$rep/quality.log"
python3 "$here/plot_n128_representative.py" --summary "$report/summary.csv" \
  --representative-summary "$rep/summary.csv" --out "$report"
python3 "$here/make_volume_html.py" --summary "$report/summary.csv" \
  --orbits "$report/orbit_summary.csv" --representative-summary "$rep/summary.csv" \
  --out "$report/index.html"
echo "N=128 representative added separately: $rep"
