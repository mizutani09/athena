#!/usr/bin/env bash
set -uo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor238_face_20261228"
root=${1:-"$base/stress_local"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
binary=${WOR238_ATHENA:-"$repo/bin/athena"}
input="$base/athinput.wor238_full3d"
end_time=${WOR238_STRESS_TLIM:-0.001}
block=${WOR238_STRESS_BLOCK:-16}
cfl=${WOR238_STRESS_CFL:-0.002}
nx1=${WOR238_STRESS_NX1:-32}
nx2=${WOR238_STRESS_NX2:-16}
nx3=${WOR238_STRESS_NX3:-16}
amplitude=${WOR238_STRESS_AMPLITUDE:-2.5}
width=${WOR238_STRESS_WIDTH:-0.02}
opacity=${WOR238_STRESS_OPACITY:-0.02}
methods=${WOR238_STRESS_METHODS:-'B D'}
solver=${WOR238_STRESS_SOLVER:-fgmres}
preconditioner=${WOR238_STRESS_PRECONDITIONER:-mg_vcycle}
max_iterations=${WOR238_STRESS_MAX_ITERATIONS:-200}
restart=${WOR238_STRESS_RESTART:-20}
linearity_check=${WOR238_STRESS_LINEARITY_CHECK:-false}
coefficient_diagnostics=${WOR238_STRESS_COEFFICIENT_DIAGNOSTICS:-false}
printf 'case,method,exit_code,fatal,newton_failed,completed\n' > "$root/status.csv"
for spec in 'sharp 1.0 0.5' 'thick_face 1000.0 0.5' \
            'thick_inner 1000.0 0.53125' 'thin_face_01 0.1 0.5' \
            'thin_face 0.001 0.5'; do
  read -r label jump position <<< "$spec"
  if [[ -n "${WOR238_STRESS_ONLY:-}" && " $WOR238_STRESS_ONLY " != *" $label "* ]]; then
    continue
  fi
  for method in $methods; do
    run="$root/${label}_${method}"
    mkdir -p "$run"
    mpirun -np 2 "$binary" -i "$input" -d "$run" \
      "job/problem_id=stress_${label}_${method}" \
      "mesh/nx1=$nx1" "mesh/nx2=$nx2" "mesh/nx3=$nx3" \
      "meshblock/nx1=$block" "meshblock/nx2=$block" "meshblock/nx3=$block" \
      mesh/x1min=0 mesh/x1max=2 mesh/x2min=0 mesh/x2max=1 \
      mesh/x3min=0 mesh/x3max=1 \
      time/nlim=200 "time/tlim=$end_time" "time/cfl_number=$cfl" time/xorder=2 \
      output1/dcycle=1 "output2/dt=$end_time" "output3/dt=$end_time" \
      problem/problem_type=wor238_trial \
      problem/wor238_profile=oblique_gaussian problem/wor238_center=0.5 \
      "problem/wor238_width=$width" problem/wor238_kx=1 problem/wor238_ky=1 \
      "problem/wor238_amplitude=$amplitude" problem/v0=0 \
      "problem/opacity_mass_coeff=$opacity" \
      "problem/wor238_opacity_jump=$jump" \
      "problem/wor238_jump_position=$position" \
      problem/force_lambda_one_third=false \
      nrfld/nr_threshold=1e-10 nrfld/threshold=1e-10 \
      "nrfld/linear_solver=$solver" \
      "nrfld/linear_preconditioner=$preconditioner" \
      "nrfld/linear_max_iterations=$max_iterations" \
      "nrfld/fgmres_restart=$restart" \
      "nrfld/fgmres_linearity_check=$linearity_check" \
      "nrfld/coefficient_diagnostics=$coefficient_diagnostics" \
      fld/fixed_flux_limiter=false "fld/wor238_face_method=$method" \
      > "$run/run.log" 2>&1
    code=$?
    fatal=$(grep -c 'FATAL ERROR' "$run/run.log" || true)
    failed=$(grep -c 'Newton-Raphson solve failed' "$run/run.log" || true)
    completed=$(grep -c 'Terminating on' "$run/run.log" || true)
    printf '%s,%s,%d,%d,%d,%d\n' "$label" "$method" "$code" "$fatal" \
        "$failed" "$completed" >> "$root/status.csv"
    printf '%s %s exit=%d fatal=%d Newton_failed=%d completed=%d\n' \
        "$label" "$method" "$code" "$fatal" "$failed" "$completed"
  done
done
