#!/usr/bin/env bash
# N128 Planck-opacity x Rosseland-floor control using the same initial cell means.
set -euo pipefail
audit=${1:?specify raw audit root}
floor_mode=${2:?specify on or off}
case "$floor_mode" in on|off) ;; *) exit 2;; esac
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_low_rad_floor_src/bin/athena"
base="$audit/thermal128_lowtiny_one_floor_${floor_mode}/input.used"
name="thermal128_lowtiny_one_floor_${floor_mode}_kappa100"
run="$audit/$name"
mkdir -p "$run/out"
python3 - "$base" "$run/input.used" "$name" "$floor_mode" <<'PY'
from pathlib import Path
import sys

base, output = map(Path, sys.argv[1:3])
name, mode = sys.argv[3:]
text = base.read_text()
old = f'problem_id = thermal128_lowtiny_one_floor_{mode}'
assert text.count(old) == 1
assert text.count('kappa_p = 1.0e6') == 1
text = text.replace(old, f'problem_id = {name}')
text = text.replace('kappa_p = 1.0e6', 'kappa_p = 1.0e8')
output.write_text(text)
PY
sha256sum "$binary" "$run/input.used" > "$run/inputs.sha256"
(
  cd "$run"
  mpirun -n 8 "$binary" -i input.used -d out > run.log 2>&1
)
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/$name.full3d.00001.athdf"
