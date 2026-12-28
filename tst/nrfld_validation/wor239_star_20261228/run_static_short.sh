#!/usr/bin/env bash
# Short static pressure-equilibrium regression; physics switches retained.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor239_star_20261228"
root=${1:-"$base/static_short_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
awk '/^<fld>/{print; print "radiation_star_state = A";
  print "radiation_star_diagnostics = true";
  print "mixed_frame_transport = true"; next} {print}' \
  "$repo/inputs/radiation/athinput.nrfld_static_equilibrium" > "$root/input"
for mode in ${WOR239_MODES:-A B C}; do
  run="$root/$mode"
  mkdir -p "$run"
  mpirun -np 2 "$repo/bin/athena" -i "$root/input" -d "$run" \
    job/problem_id="wor239_static_$mode" \
    mesh/nx1=16 mesh/nx2=16 mesh/nx3=4 \
    mesh/x3min=-128 mesh/x3max=128 \
    time/tlim=18.8884724652487 time/nlim=2000 \
    nrfld/nr_threshold=1e-10 nrfld/threshold=1e-10 \
    output2/dt=18.8884724652487 output3/dt=18.8884724652487 \
    "fld/radiation_star_state=$mode" > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
  echo "$mode complete"
done
