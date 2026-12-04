#!/usr/bin/env bash
# N128 physical cold-background diagnostic with the disposable TINY_NUMBER=1e-40 build.
set -euo pipefail
audit=${1:?specify local raw audit root}
ambient=${2:?specify one or micro}
floor_mode=${3:?specify on or off}
case "$ambient" in one) temperature=1;; micro) temperature=1e-6;; *) exit 2;; esac
case "$floor_mode" in on) floor=1.0e-2;; off) floor=0.0;; *) exit 2;; esac
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_low_rad_floor_src/bin/athena"
base="$report/logs/thermal128_cell_average.input"
label="thermal128_lowtiny_${ambient}_floor_${floor_mode}"
run="$audit/$label"
mkdir -p "$run/out"
python3 - "$base" "$run/input.used" "$label" "$temperature" "$floor" <<'PY'
from pathlib import Path
import sys

source, output, label, temperature, floor = sys.argv[1:]
s = Path(source).read_text()
for token in ('problem_id = thermal128_initial_cell_average',
              't_ambient = 1\n', 'sigma_r_floor = 1.0e-2'):
    assert s.count(token) == 1, token
s = s.replace('problem_id = thermal128_initial_cell_average', f'problem_id = {label}')
s = s.replace('t_ambient = 1\n', f't_ambient = {temperature}\n')
s = s.replace('sigma_r_floor = 1.0e-2', f'sigma_r_floor = {floor}')
Path(output).write_text(s)
PY
sha256sum "$binary" "$run/input.used" "$report/thermal_low_rad_floor_diagnostic.patch" > "$run/inputs.sha256"
(
  cd "$run"
  mpirun -n 8 "$binary" -i "$run/input.used" -d "$run/out" > "$run/run.log" 2>&1
)
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/${label}.full3d.00001.athdf"
printf '%s complete\n' "$label"
