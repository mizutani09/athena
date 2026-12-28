#!/usr/bin/env bash
# Short fixed-boundary radiative shock tube for the A/B/C pilot.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor239_star_20261228"
root=${1:-"$base/shock_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
nx1=${WOR239_NX1:-32}
tlim=${WOR239_TLIM:-0.002}
cfl=${WOR239_CFL:-0.01}
vl=${WOR239_VL:-0.0}
vr=${WOR239_VR:-0.0}
transverse_max=$(python3 -c "print(4.0/$nx1)")
transverse_slice=$(python3 -c "print(2.0/$nx1)")
awk '/^<fld>/{print; print "radiation_star_state = A";
  print "radiation_star_diagnostics = true"; next} {print}' \
  "$repo/inputs/radiation/athinput.nrfld_shock_tube" > "$root/input"
for mode in ${WOR239_MODES:-A B C}; do
  run="$root/$mode"
  mkdir -p "$run"
  mpirun -np 2 "$repo/bin/athena" -i "$root/input" -d "$run" \
    job/problem_id="wor239_shock_$mode" \
    "mesh/nx1=$nx1" mesh/nx2=4 mesh/nx3=4 \
    mesh/x2min=0 "mesh/x2max=$transverse_max" \
    mesh/x3min=0 "mesh/x3max=$transverse_max" \
    meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
    "output2/x2_slice=$transverse_slice" "output2/x3_slice=$transverse_slice" \
    "output3/x2_slice=$transverse_slice" "output3/x3_slice=$transverse_slice" \
    "output2/dt=$tlim" "output3/dt=$tlim" \
    time/nlim=300 "time/tlim=$tlim" "time/cfl_number=$cfl" \
    "problem/v0_L=$vl" "problem/v0_R=$vr" \
    "fld/radiation_star_state=$mode" > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
  echo "$mode complete"
done
