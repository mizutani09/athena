#!/usr/bin/env bash
# Fourth corner of the N64 ambient x Rosseland-floor factorial.
set -euo pipefail
audit=${1:?specify local raw audit root}
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_average_src/bin/athena"
base="$audit/thermal64_ambient_microkelvin_relaxed/input.used"
run="$audit/thermal64_ambient_microkelvin_floor_off"
mkdir -p "$run/out"
input="$run/input.used"
python3 - "$base" "$input" <<'PY'
from pathlib import Path
import sys

source, output = sys.argv[1:]
s = Path(source).read_text()
assert s.count('problem_id = thermal64_ambient_microkelvin_relaxed') == 1
assert s.count('sigma_r_floor = 1.0e-2') == 1
s = s.replace('problem_id = thermal64_ambient_microkelvin_relaxed',
              'problem_id = thermal64_ambient_microkelvin_floor_off')
s = s.replace('sigma_r_floor = 1.0e-2', 'sigma_r_floor = 0.0')
Path(output).write_text(s)
PY
sha256sum "$binary" "$input" "$report/thermal_cell_average_init_diagnostic.patch" > "$run/inputs.sha256"
(
  cd "$run"
  mpirun -n 1 "$binary" -i "$input" -d "$run/out" > "$run/run.log" 2>&1
)
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/thermal64_ambient_microkelvin_floor_off.full3d.00001.athdf"
printf 'N64 microkelvin floor-off complete\n'
