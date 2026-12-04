#!/usr/bin/env bash
# Reproduce the diagnostic 1e-6 K ambient control with explicit relaxed NR gate.
set -euo pipefail
audit=${1:?specify local raw audit root}
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_average_src/bin/athena"
source_input="$audit/thermal64_ambient_microkelvin/input.used"
run="$audit/thermal64_ambient_microkelvin_relaxed"
mkdir -p "$run/out"
input="$run/input.used"
python3 - "$source_input" "$input" <<'PY'
from pathlib import Path
import sys
source,output=sys.argv[1:]
s=Path(source).read_text()
assert s.count('problem_id = thermal64_ambient_microkelvin')==1
assert s.count('nr_threshold = 1e-7')==1
s=s.replace('problem_id = thermal64_ambient_microkelvin',
            'problem_id = thermal64_ambient_microkelvin_relaxed')
s=s.replace('nr_threshold = 1e-7',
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
test -f "$run/out/thermal64_ambient_microkelvin_relaxed.full3d.00001.athdf"
