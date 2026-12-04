#!/usr/bin/env bash
# Disposable diagnostic build with TINY_NUMBER=1e-40, allowing a 1e-6 K
# radiation equilibrium state above the Newton iterate positivity floor.
set -euo pipefail
audit=${1:?specify local raw audit root}
ambient=${2:?specify one or micro}
floor_mode=${3:?specify on or off}
case "$ambient" in
  one) base="$audit/thermal64_initial_cell_average/input.used"; old=thermal64_initial_cell_average ;;
  micro) base="$audit/thermal64_ambient_microkelvin/input.used"; old=thermal64_ambient_microkelvin ;;
  *) echo 'ambient must be one or micro' >&2; exit 2 ;;
esac
case "$floor_mode" in on) floor=1.0e-2;; off) floor=0.0;; *) exit 2;; esac
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_low_rad_floor_src/bin/athena"
label="thermal64_lowtiny_${ambient}_floor_${floor_mode}"
run="$audit/$label"
mkdir -p "$run/out"
python3 - "$base" "$run/input.used" "$old" "$label" "$floor" <<'PY'
from pathlib import Path
import sys

source, output, old, label, floor = sys.argv[1:]
s = Path(source).read_text()
assert s.count(f'problem_id = {old}') == 1
assert s.count('sigma_r_floor = 1.0e-2') == 1
s = s.replace(f'problem_id = {old}', f'problem_id = {label}')
s = s.replace('sigma_r_floor = 1.0e-2', f'sigma_r_floor = {floor}')
Path(output).write_text(s)
PY
sha256sum "$binary" "$run/input.used" "$report/thermal_low_rad_floor_diagnostic.patch" > "$run/inputs.sha256"
(
  cd "$run"
  mpirun -n 1 "$binary" -i "$run/input.used" -d "$run/out" > "$run/run.log" 2>&1
)
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/${label}.full3d.00001.athdf"
printf '%s complete\n' "$label"
