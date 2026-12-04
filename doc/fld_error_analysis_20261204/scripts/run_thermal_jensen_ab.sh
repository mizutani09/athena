#!/usr/bin/env bash
# Opt-in radiation initial-state A/B; same conservative gas cell means.
set -euo pipefail
audit=${1:?specify local raw audit root}
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_jensen_src/bin/athena"
source_input="$audit/thermal64_initial_cell_average/input.used"
for mode in conserved cell_lte; do
  run="$audit/thermal_jensen_${mode}"
  mkdir -p "$run/out"
  input="$run/input.used"
  python3 - "$source_input" "$input" "$mode" <<'PY'
from pathlib import Path
import sys
source, output, mode = sys.argv[1:]
s=Path(source).read_text()
assert s.count('problem_id = thermal64_initial_cell_average') == 1
s=s.replace('problem_id = thermal64_initial_cell_average',
            'problem_id = thermal_jensen_'+mode)
assert s.count('analytic_init_cell_average = true') == 1
s=s.replace('analytic_init_cell_average = true',
            'analytic_init_cell_average = true\n'
            'analytic_init_cell_average_radiation_lte = '+
            ('true' if mode=='cell_lte' else 'false'))
Path(output).write_text(s)
PY
  sha256sum "$binary" "$input" "$report/thermal_jensen_init_diagnostic.patch" \
    > "$run/inputs.sha256"
  (
    cd "$run"
    mpirun -n 1 "$binary" -i "$input" -d "$run/out" > "$run/run.log" 2>&1
  )
  grep -q '^Terminating on time limit' "$run/run.log"
  test -f "$run/out/thermal_jensen_${mode}.full3d.00001.athdf"
  printf '%s complete\n' "$mode"
done
