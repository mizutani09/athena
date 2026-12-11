#!/usr/bin/env bash
# Run after the N=32 local matrix and N=64 XD arrays/retries finish.
set -euo pipefail
socket=${1:?pass the existing XD ControlMaster socket}
volume_root=${2:-/home/kosuke/simulation/wor216_volume_runs_20261211}
here=$(cd "$(dirname "$0")" && pwd)
base=$(dirname "$here")
report="$here/results"
mkdir -p "$report"
ssh -S "$socket" -o ControlMaster=no mizutaniks@xd02.cfca.nao.ac.jp \
  'bash /work/mizutaniks/wor216_volume_20261211/archive_volume_runs.sh'
bash "$here/collect_volume_archives.sh" "$socket" "$volume_root"
python3 "$base/analyze_rotation.py" \
  --runs "$volume_root/n32_runs" --runs "$volume_root/xd_archived_runs" \
  --max-root-n 64 --out "$report" > "$report/analyze.log"
python3 "$base/compare_rotations.py" --summary "$report/summary.csv" \
  --out "$report" > "$report/compare.log"
python3 "$here/summarize_volume.py" --summary "$report/summary.csv" \
  --orbits "$report/orbit_summary.csv" --out "$report" --require-full \
  > "$report/quality.log"
python3 "$here/plot_volume.py" --summary "$report/summary.csv" \
  --orbits "$report/orbit_summary.csv" \
  --planar-summary "$base/rotation_results_20261210/summary.csv" \
  --out "$report"
html_args=()
if [[ -f "$here/n128_representative/summary.csv" ]]; then
  html_args+=(--representative-summary "$here/n128_representative/summary.csv")
  python3 "$here/plot_n128_representative.py" --summary "$report/summary.csv" \
    --representative-summary "$here/n128_representative/summary.csv" --out "$report"
fi
python3 "$here/make_volume_html.py" --summary "$report/summary.csv" \
  --orbits "$report/orbit_summary.csv" "${html_args[@]}" \
  --out "$report/index.html"
echo "Full N=32/64 matrix passed. Results: $report"
