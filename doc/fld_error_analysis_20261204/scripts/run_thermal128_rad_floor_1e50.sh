#!/usr/bin/env bash
# One-condition lower-floor sensitivity check. Requires the prior 1e-40 disposable build.
set -euo pipefail
audit=${1:?specify local raw audit root}
base_source="$audit/thermal_low_rad_floor_src"
source="$audit/thermal_low_rad_floor_1e50_src"
test -d "$base_source"
test ! -e "$source"
cp -a "$base_source" "$source"
python3 - "$source" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1]) / 'src'
for name in ('defs.hpp.in', 'defs.hpp'):
    path = root / name
    text = path.read_text()
    old = '#define TINY_NUMBER 1.0e-40'
    assert text.count(old) == 1
    path.write_text(text.replace(old, '#define TINY_NUMBER 1.0e-50'))
PY
make -C "$source" -j8 > "$audit/thermal_low_rad_floor_1e50_build.log" 2>&1
name=thermal128_lowtiny1e50_micro_floor_off
run="$audit/$name"
mkdir -p "$run/out"
python3 - "$audit/thermal128_lowtiny_micro_floor_off/input.used" "$run/input.used" <<'PY'
from pathlib import Path
import sys

text = Path(sys.argv[1]).read_text()
old = 'problem_id = thermal128_lowtiny_micro_floor_off'
assert text.count(old) == 1
Path(sys.argv[2]).write_text(text.replace(old, 'problem_id = thermal128_lowtiny1e50_micro_floor_off'))
PY
sha256sum "$source/bin/athena" "$run/input.used" > "$run/inputs.sha256"
(
  cd "$run"
  mpirun -n 8 "$source/bin/athena" -i input.used -d out > run.log 2>&1
)
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/$name.full3d.00001.athdf"
