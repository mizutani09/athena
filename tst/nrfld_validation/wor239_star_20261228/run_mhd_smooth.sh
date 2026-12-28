#!/usr/bin/env bash
# Nonzero-field HLLD-FLD A/B/C comparison on a periodic smooth perturbation.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor239_star_20261228"
root=${1:-"$base/mhd_smooth_runs"}
rho0=${WOR239_RHO0:-1000}
amplitude=${WOR239_AMPLITUDE:-0.05}
pressure_amplitude=${WOR239_PRESSURE_AMPLITUDE:-0.02}
steps=${WOR239_STEPS:-2}
kappa_p=${WOR239_KAPPA_P:-1.0}
kappa_r=${WOR239_KAPPA_R:-1.0}
tlim=$(python3 -c "print($steps*0.0001)")
mkdir -p "$root"
root=$(cd "$root" && pwd)
awk '/^<fld>/{print; print "radiation_star_state = A";
  print "radiation_star_diagnostics = true"; next} {print}' \
  "$repo/inputs/radiation/athinput.nrfld_lis_performance_ideal_64" > "$root/input"
for mode in ${WOR239_MODES:-A B C}; do
  run="$root/$mode"
  mkdir -p "$run"
  mpirun -np 2 "$repo/bin/athena" -i "$root/input" -d "$run" \
    job/problem_id="wor239_mhd_$mode" \
    mesh/nx1=16 mesh/nx2=16 mesh/nx3=16 \
    meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
    "time/nlim=$steps" "time/tlim=$tlim" time/ncycle_out=1 \
    "problem/rho0=$rho0" "problem/density_amplitude=$amplitude" \
    "problem/pressure_amplitude=$pressure_amplitude" \
    "problem/kappa_p=$kappa_p" "problem/kappa_r=$kappa_r" \
    output2/dcycle=1 "fld/radiation_star_state=$mode" > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
  echo "$mode complete"
done
