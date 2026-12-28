#!/usr/bin/env bash
# Same executable and controls for A/B/C. Output is deliberately local.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor239_star_20261228"
root=${1:-"$base/pulse_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
awk '/^<fld>/{print; print "radiation_star_state = A";
  print "radiation_star_diagnostics = true"; next} {print}' \
  "$repo/inputs/radiation/athinput.nrfld_advect_pulse" > "$root/input"
for mode in ${WOR239_MODES:-A B C}; do
  run="$root/$mode"
  mkdir -p "$run"
  mpirun -np 2 "$repo/bin/athena" -i "$root/input" -d "$run" \
    job/problem_id="wor239_pulse_$mode" \
    mesh/nx1=32 mesh/nx2=4 mesh/nx3=4 \
    mesh/x1min=-32 mesh/x1max=32 \
    meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
    time/nlim=10 time/tlim=0.1 time/cfl_number=0.03 \
    output1/dcycle=1 output2/dt=0.1 output3/dt=0.1 \
    problem/T1=1.2e7 problem/w=8.0 problem/v0=0 \
    nrfld/nr_threshold=1e-10 nrfld/threshold=1e-10 \
    "fld/radiation_star_state=$mode" > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
  echo "$mode complete"
done
