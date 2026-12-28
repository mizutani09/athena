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
rho_l=${WOR239_RHO_L:-1e-5}
rho_r=${WOR239_RHO_R:-1e-5}
temp_l=${WOR239_T_L:-1.5e6}
temp_r=${WOR239_T_R:-3.0e5}
er_l=${WOR239_ER_L:-}
er_r=${WOR239_ER_R:-}
opacity_p=${WOR239_OPACITY_P:-1e6}
opacity_r=${WOR239_OPACITY_R:-1e8}
mixed=${WOR239_MIXED:-0}
fixed_dt=${WOR239_FIXED_DT:-}
nlim=${WOR239_NLIM:-300}
nr_diagnostic=${WOR239_NR_DIAGNOSTIC:-0}
nr_update_cap=${WOR239_NR_UPDATE_CAP:-}
transverse_max=$(python3 -c "print(4.0/$nx1)")
transverse_slice=$(python3 -c "print(2.0/$nx1)")
awk -v er_l="$er_l" -v er_r="$er_r" -v mixed="$mixed" \
    -v fixed_dt="$fixed_dt" -v nr_diagnostic="$nr_diagnostic" \
    -v nr_update_cap="$nr_update_cap" \
  '/^<nrfld>/{print; if (nr_diagnostic != 0)
    print "diagnostic_verbosity = " nr_diagnostic;
    if (nr_update_cap != "") print "max_update_fraction = " nr_update_cap;
    next}
  /^<fld>/{print; print "radiation_star_state = A";
  print "radiation_star_diagnostics = true";
  if (mixed == 1) {print "include_mixed_frame_terms = true";
    print "mixed_frame_transport = true"} next}
  /^<problem>/{print;
    if (er_l != "") print "wor239_Er0_L_code = " er_l;
    if (er_r != "") print "wor239_Er0_R_code = " er_r;
    if (fixed_dt != "") print "wor239_fixed_dt = " fixed_dt;
    next} {print}' \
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
    "time/nlim=$nlim" "time/tlim=$tlim" "time/cfl_number=$cfl" \
    "problem/v0_L=$vl" "problem/v0_R=$vr" \
    "problem/rho0_L=$rho_l" "problem/rho0_R=$rho_r" \
    "problem/T0_L=$temp_l" "problem/T0_R=$temp_r" \
    "fld/const_opacity_P=$opacity_p" \
    "fld/const_opacity_R=$opacity_r" \
    "fld/radiation_star_state=$mode" > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
  echo "$mode complete"
done
