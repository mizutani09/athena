#!/usr/bin/env bash
# Acceptance-gate control for the N64 opacity-floor-off branch.
set -euo pipefail
audit=${1:?specify local raw audit root}
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_average_src/bin/athena"
base="$audit/thermal64_opacity_floor_zero/input.used"
run="$audit/thermal64_opacity_floor_off_relaxed"
mkdir -p "$run/out"
input="$run/input.used"
python3 - "$base" "$input" <<'PY'
from pathlib import Path
import sys

source, output = sys.argv[1:]
s = Path(source).read_text()
assert s.count('problem_id = thermal64_opacity_floor_zero') == 1
assert s.count('nr_threshold = 1e-7') == 1
s = s.replace('problem_id = thermal64_opacity_floor_zero',
              'problem_id = thermal64_opacity_floor_off_relaxed')
s = s.replace('nr_threshold = 1e-7',
              'nr_threshold = 1e-7\n'
              'nr_accept_l2_threshold = 1e-5\n'
              'nr_accept_max_threshold = 1e-5')
Path(output).write_text(s)
PY
sha256sum "$binary" "$input" "$report/thermal_cell_average_init_diagnostic.patch" > "$run/inputs.sha256"
(
  cd "$run"
  mpirun -n 1 "$binary" -i "$input" -d "$run/out" > "$run/run.log" 2>&1
)
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/thermal64_opacity_floor_off_relaxed.full3d.00001.athdf"
printf 'N64 1 K floor-off relaxed-gate control complete\n'
