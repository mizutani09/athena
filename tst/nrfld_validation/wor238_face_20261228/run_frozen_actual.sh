#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor238_face_20261228"
root=${1:-"$base/actual_frozen_runs"}
xorder=${WOR238_XORDER:-2}
methods=${WOR238_METHODS:-'A B C D D_normal_only'}
layouts=${WOR238_LAYOUTS:-'one split split8'}
mkdir -p "$root"
root=$(cd "$root" && pwd)
for layout in $layouts; do
  if [[ "$layout" == one ]]; then block=16; ranks=1;
  elif [[ "$layout" == split ]]; then block=8; ranks=2;
  else block=8; ranks=8; fi
  for method in $methods; do
    run="$root/${layout}_${method}"
    if [[ -f "$run/run.log" ]] && grep -q 'Terminating on cycle limit' "$run/run.log"; then
      continue
    fi
    mkdir -p "$run/faces"
    WOR238_FACE_DUMP_DIR="$run/faces" mpirun -np "$ranks" "$repo/bin/athena" \
      -i "$base/athinput.wor238_base" -d "$run" \
      "job/problem_id=wor238_${layout}_${method}" \
      time/nlim=1 time/tlim=0.01 "time/xorder=$xorder" \
      mesh/nx1=16 mesh/nx2=16 mesh/nx3=16 \
      mesh/x1min=0 mesh/x1max=1 mesh/x2min=0 mesh/x2max=1 \
      mesh/x3min=0 mesh/x3max=1 \
      "meshblock/nx1=$block" "meshblock/nx2=$block" "meshblock/nx3=$block" \
      problem/problem_type=wor238_trial problem/wor238_kx=3 \
      problem/wor238_ky=4 problem/wor238_amplitude=0.4 \
      problem/wor238_phase=0.31 problem/v0=0 \
      problem/opacity_mass_coeff=3.490658503988659 \
      problem/force_lambda_one_third=false \
      nrfld/nr_threshold=1e-10 nrfld/threshold=1e-10 \
      fld/fixed_flux_limiter=false "fld/wor238_face_method=$method" \
      > "$run/run.log" 2>&1
    if grep -q 'FATAL ERROR\|Newton-Raphson solve failed' "$run/run.log"; then
      echo "Run failed: $run" >&2
      exit 1
    fi
  done
done
