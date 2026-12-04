#!/usr/bin/env bash
# Matched N128 source/input A/B; run each mode in a separate invocation.
set -euo pipefail
audit=${1:?specify local raw audit root}
mode=${2:?specify floor_on or floor_off}
label=${3:-$mode}
[[ $mode == floor_on || $mode == floor_off ]]
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_average_src/bin/athena"
base="$report/logs/thermal128_cell_average.input"
  run="$audit/thermal128_opacity_${label}"
  mkdir -p "$run/out"
  input="$run/input.used"
  python3 - "$base" "$input" "$mode" "$label" <<'PY'
from pathlib import Path
import sys
source,output,mode,label=sys.argv[1:]
s=Path(source).read_text()
assert s.count('problem_id = thermal128_initial_cell_average')==1
assert s.count('sigma_r_floor = 1.0e-2')==1
s=s.replace('problem_id = thermal128_initial_cell_average','problem_id = thermal128_opacity_'+label)
if mode=='floor_off':s=s.replace('sigma_r_floor = 1.0e-2','sigma_r_floor = 0.0')
Path(output).write_text(s)
PY
  sha256sum "$binary" "$input" "$report/thermal_cell_average_init_diagnostic.patch" > "$run/inputs.sha256"
  (
    cd "$run"
    mpirun -n 8 "$binary" -i "$input" -d "$run/out" > "$run/run.log" 2>&1
  )
  grep -q '^Terminating on time limit' "$run/run.log"
  test -f "$run/out/thermal128_opacity_${label}.full3d.00001.athdf"
  printf '%s complete\n' "$label"
