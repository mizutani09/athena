#!/usr/bin/env bash
# One-step cold-background Newton audit. A failed strict solve is a result.
set -euo pipefail
audit=${1:?specify local raw audit root}
dt=${2:?specify dt in seconds}
floor_mode=${3:-on}
case "$floor_mode" in on) floor=1.0e-2;; off) floor=0.0;; *) exit 2;; esac
case "$dt" in 1e-9|1e-10|1e-11|1e-12) ;; *) echo 'unsupported dt' >&2; exit 2;; esac
report=$(cd "$(dirname "$0")/.." && pwd)
binary="$audit/thermal_init_average_src/bin/athena"
base="$audit/thermal64_ambient_microkelvin/input.used"
label="thermal64_cold_newton_dt_${dt}_floor_${floor_mode}"
run="$audit/$label"
mkdir -p "$run/out"
python3 - "$base" "$run/input.used" "$label" "$dt" "$floor" <<'PY'
from pathlib import Path
import sys

source, output, label, dt, floor = sys.argv[1:]
s = Path(source).read_text()
for token in ('problem_id = thermal64_ambient_microkelvin',
              'sigma_r_floor = 1.0e-2', 'dt0 = 1e-9', 'nlim = 200', 'tlim = 1e-7'):
    assert s.count(token) == 1, token
s = s.replace('problem_id = thermal64_ambient_microkelvin', f'problem_id = {label}')
s = s.replace('sigma_r_floor = 1.0e-2', f'sigma_r_floor = {floor}')
s = s.replace('dt0 = 1e-9', f'dt0 = {dt}')
s = s.replace('nlim = 200', 'nlim = 3')
s = s.replace('tlim = 1e-7', f'tlim = {dt}')
Path(output).write_text(s)
PY
sha256sum "$binary" "$run/input.used" "$report/thermal_cell_average_init_diagnostic.patch" > "$run/inputs.sha256"
set +e
(
  cd "$run"
  mpirun -n 1 "$binary" -i "$run/input.used" -d "$run/out" > "$run/run.log" 2>&1
)
rc=$?
set -e
printf '%s\n' "$rc" > "$run/exit_code.txt"
grep -aE '^\[NR\] status=|^Terminating on|^  what\(' "$run/run.log" | tail -4 || true
exit 0
