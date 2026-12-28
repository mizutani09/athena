#!/usr/bin/env bash
# Short Mach 2/5 radiative-shock robustness pilot at a coarse resolution.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor239_star_20261228"
mach=${WOR239_MACH:-2}
nx1=${WOR239_NX1:-64}
tlim=${WOR239_TLIM:-0.00001}
amr=${WOR239_AMR:-0}
ranks=${WOR239_RANKS:-2}
root=${1:-"$base/mach${mach}_pilot_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
read -r xmin xmax <<< "$(if [[ $mach == 2 ]]; then echo '-1000 500'; else echo '-4000 2000'; fi)"
halfwidth=$(python3 -c "print(2.0*($xmax-$xmin)/$nx1)")
amr_args=()
if [[ $amr == 1 ]]; then
  amr_args=(mesh/refinement=adaptive mesh/numlevel=2
            problem/use_amr_refinement=true)
fi
awk '/^<fld>/{print; print "radiation_star_state = A";
  print "radiation_star_diagnostics = true"; next} {print}' \
  "$repo/inputs/radiation/athinput.nrfld_radiative_shock_mach$mach" > "$root/input"
for mode in ${WOR239_MODES:-A B C}; do
  run="$root/$mode"
  mkdir -p "$run"
  mpirun -np "$ranks" "$repo/bin/athena" -i "$root/input" -d "$run" \
    job/problem_id="wor239_mach${mach}_$mode" \
    "mesh/nx1=$nx1" "mesh/x2min=-$halfwidth" "mesh/x2max=$halfwidth" \
    "mesh/x3min=-$halfwidth" "mesh/x3max=$halfwidth" \
    time/nlim=200 "time/tlim=$tlim" time/cfl_number=0.03 \
    "output2/dt=$tlim" "output3/dt=$tlim" \
    "${amr_args[@]}" \
    "fld/radiation_star_state=$mode" > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
  echo "$mode complete"
done
