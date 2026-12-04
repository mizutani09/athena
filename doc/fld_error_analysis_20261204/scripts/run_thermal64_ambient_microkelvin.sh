#!/usr/bin/env bash
# Keep the production thermal-wave sigma_R floor and set only ambient T=1e-6 K.
set -euo pipefail
audit=${1:?specify local raw audit root}
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_average_src/bin/athena"
source_input="$audit/thermal64_initial_cell_average/input.used"
run="$audit/thermal64_ambient_microkelvin"
mkdir -p "$run/out"
input="$run/input.used"
python3 - "$source_input" "$input" <<'PY'
from pathlib import Path
import sys
source, output=sys.argv[1:]
s=Path(source).read_text()
assert s.count('problem_id = thermal64_initial_cell_average')==1
assert s.count('t_ambient = 1\n')==1
s=s.replace('problem_id = thermal64_initial_cell_average',
            'problem_id = thermal64_ambient_microkelvin')
s=s.replace('t_ambient = 1\n','t_ambient = 1e-6\n')
Path(output).write_text(s)
PY
sha256sum "$binary" "$input" "$report/thermal_cell_average_init_diagnostic.patch" > "$run/inputs.sha256"
(
  cd "$run"
  mpirun -n 1 "$binary" -i "$input" -d "$run/out" > "$run/run.log" 2>&1
)
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/thermal64_ambient_microkelvin.full3d.00001.athdf"
