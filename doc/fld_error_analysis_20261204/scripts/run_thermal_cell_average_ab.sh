#!/usr/bin/env bash
# Run a matched N64 A/B with only the analytic initial projection toggled.
# Usage: run_thermal_cell_average_ab.sh AUDIT_ROOT
set -euo pipefail
audit=${1:?specify raw audit root}
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_average_src/bin/athena"
base="$report/logs/thermal64.input"
for mode in center cell_average; do
  run="$audit/thermal64_initial_${mode}"
  mkdir -p "$run/out"
  input="$run/input.used"
  python3 - "$base" "$input" "$mode" <<'PY'
from pathlib import Path
import sys
base, out, mode = sys.argv[1:]
s = Path(base).read_text().replace('problem_id = uniform64_final',
    'problem_id = thermal64_initial_'+mode)
s = s.replace('analytic_init_lte = true',
    'analytic_init_lte = true\nanalytic_init_cell_average = '+
    ('true' if mode == 'cell_average' else 'false'))
Path(out).write_text(s)
PY
  sha256sum "$binary" "$input" "$report/thermal_cell_average_init_diagnostic.patch" \
    > "$run/inputs.sha256"
  (
    cd "$run"
    mpirun -n 1 "$binary" -i "$input" -d "$run/out" > "$run/run.log" 2>&1
  )
  grep -q '^Terminating on time limit' "$run/run.log"
  test -f "$run/out/thermal64_initial_${mode}.full3d.00001.athdf"
  printf '%s complete\n' "$mode"
done
