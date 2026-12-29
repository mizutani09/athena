#!/usr/bin/env bash
# Fixed-lambda finite-amplitude right-going simple-wave Riemann fan.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
root=${1:-"$repo/tst/nrfld_validation/wor239_star_20261228/rarefaction_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
nx1=${WOR239_NX1:-64}
tlim=${WOR239_TLIM:-0.03}
rho_l=${WOR239_RHO_L:-0.2}
rho_r=${WOR239_RHO_R:-5.0}
python3 - "$rho_l" "$rho_r" > "$root/states" <<'PY'
import math,sys
left,right=map(float,sys.argv[1:])
assert 0<left<1<right
gamma=5/3
A=gamma*.6
B=4*2/9
c=lambda rho:math.sqrt(A*rho**(2/3)+B*rho**(1/3))
def J(y): return 3*(math.sqrt(y*(A*y+B))+B/math.sqrt(A)*math.asinh(math.sqrt(A*y/B)))
for rho in (left,right):
    u=J(rho**(1/3))-J(1)-c(1)
    p=.6*rho**gamma
    print(f'{rho*1e-5:.17g} {p/rho*(1e9/1e-5)/8.3144621e7:.17g} {u*1e7:.17g} {2*rho**(4/3):.17g}')
PY
read -r rl tl vl el < "$root/states"
read -r rr tr vr er < <(tail -1 "$root/states")
awk -v el="$el" -v er="$er" -v tlim="$tlim" '
  /^<fld>/{print; print "radiation_star_state = B";
    print "include_mixed_frame_terms = true";
    print "mixed_frame_transport = true";
    print "fixed_flux_limiter = true"; next}
  /^fixed_flux_limiter[[:space:]]*=/{next}
  /^<problem>/{print; print "wor239_Er0_L_code = " el;
    print "wor239_Er0_R_code = " er; next}
  {print}' "$repo/inputs/radiation/athinput.nrfld_shock_tube" > "$root/input"
width=$(awk -v n="$nx1" 'BEGIN{printf "%.17g",4/n}')
slice=$(awk -v n="$nx1" 'BEGIN{printf "%.17g",2/n}')
for mode in ${WOR239_MODES:-B C}; do
  run="$root/$mode"
  mkdir -p "$run"
  extra=()
  if [[ ${WOR239_STRICT_ZERO:-0} == 1 ]]; then
    extra+=(fld/cut_diff=true fld/const_opacity_P=0)
  fi
  mpirun -np 2 "$repo/bin/athena" -i "$root/input" -d "$run" \
    "job/problem_id=wor239_fan_${mode}" \
    "mesh/nx1=$nx1" mesh/nx2=4 mesh/nx3=4 \
    mesh/x2min=0 "mesh/x2max=$width" mesh/x3min=0 "mesh/x3max=$width" \
    meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
    "output2/x2_slice=$slice" "output2/x3_slice=$slice" \
    "output3/x2_slice=$slice" "output3/x3_slice=$slice" \
    "output2/dt=$tlim" "output3/dt=$tlim" output1/dcycle=10000 \
    "time/tlim=$tlim" time/cfl_number=0.06 time/nlim=10000 \
    "problem/rho0_L=$rl" "problem/rho0_R=$rr" \
    "problem/T0_L=$tl" "problem/T0_R=$tr" \
    "problem/v0_L=$vl" "problem/v0_R=$vr" \
    fld/const_opacity_P=1e-20 fld/const_opacity_R=1e20 \
    fld/fixed_flux_limiter=true fld/include_radiation_force=true \
    "fld/radiation_star_state=$mode" \
    "${extra[@]}" \
    > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on time limit' "$run/run.log"
  printf '%s complete\n' "$mode"
done
