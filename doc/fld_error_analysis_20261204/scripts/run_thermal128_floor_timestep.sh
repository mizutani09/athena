#!/usr/bin/env bash
# Frozen-source diagnostic: same N128 cell-average state, paired Rosseland
# floors, with a matched half or quarter time step. Run one case per invocation.
set -euo pipefail
audit=${1:?specify local raw audit root}
mode=${2:?specify half or quarter}
floor_mode=${3:-off}
case "$mode" in
  half) dt=5e-10 ;;
  quarter) dt=2.5e-10 ;;
  *) echo 'mode must be half or quarter' >&2; exit 2 ;;
esac
case "$floor_mode" in
  on) floor=1.0e-2 ;;
  off) floor=0.0 ;;
  *) echo 'floor_mode must be on or off' >&2; exit 2 ;;
esac
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_average_src/bin/athena"
base="$report/logs/thermal128_cell_average.input"
run="$audit/thermal128_opacity_floor_${floor_mode}_dt_${mode}"
mkdir -p "$run/out"
input="$run/input.used"
python3 - "$base" "$input" "$mode" "$dt" "$floor_mode" "$floor" <<'PY'
from pathlib import Path
import sys

source, output, mode, dt, floor_mode, floor = sys.argv[1:]
s = Path(source).read_text()
assert s.count('problem_id = thermal128_initial_cell_average') == 1
assert s.count('sigma_r_floor = 1.0e-2') == 1
assert s.count('dt0 = 1e-9') == 1
assert s.count('nlim = 200') == 1
s = s.replace('problem_id = thermal128_initial_cell_average',
              f'problem_id = thermal128_opacity_floor_{floor_mode}_dt_{mode}')
s = s.replace('sigma_r_floor = 1.0e-2', f'sigma_r_floor = {floor}')
s = s.replace('dt0 = 1e-9', f'dt0 = {dt}')
s = s.replace('nlim = 200', 'nlim = 500')
Path(output).write_text(s)
PY
sha256sum "$binary" "$input" "$report/thermal_cell_average_init_diagnostic.patch" > "$run/inputs.sha256"
(
  cd "$run"
  mpirun -n 8 "$binary" -i "$input" -d "$run/out" > "$run/run.log" 2>&1
)
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/thermal128_opacity_floor_${floor_mode}_dt_${mode}.full3d.00001.athdf"
printf 'floor-%s dt/%s complete\n' "$floor_mode" "$mode"
