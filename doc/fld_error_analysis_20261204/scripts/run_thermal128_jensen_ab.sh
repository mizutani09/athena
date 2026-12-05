#!/usr/bin/env bash
# Test the effect of averaging a_r T^4 separately from gas temperature at N128.
set -euo pipefail
audit=${1:?specify local raw audit root}
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_jensen_src/bin/athena"
source_input="$audit/thermal128_opacity_floor_on/input.used"
for mode in conserved cell_lte; do
  run="$audit/thermal128_jensen_${mode}"
  mkdir -p "$run/out"
  python3 - "$source_input" "$run/input.used" "$mode" <<'PY'
from pathlib import Path
import sys
source, target, mode = sys.argv[1:]
content = Path(source).read_text()
assert content.count('problem_id = thermal128_opacity_floor_on') == 1
assert content.count('analytic_init_cell_average = true') == 1
content = content.replace('problem_id = thermal128_opacity_floor_on',
                          'problem_id = thermal128_jensen_' + mode)
content = content.replace('analytic_init_cell_average = true',
                          'analytic_init_cell_average = true\n'
                          'analytic_init_cell_average_radiation_lte = ' +
                          ('true' if mode == 'cell_lte' else 'false'))
Path(target).write_text(content)
PY
  sha256sum "$binary" "$run/input.used" "$report/thermal_jensen_init_diagnostic.patch" \
    > "$run/inputs.sha256"
  (cd "$run" && mpirun -n 8 "$binary" -i "$run/input.used" -d "$run/out" \
    > "$run/run.log" 2>&1)
  grep -q '^Terminating on time limit' "$run/run.log"
  test -f "$run/out/thermal128_jensen_${mode}.full3d.00001.athdf"
  printf '%s complete\n' "$mode"
done
