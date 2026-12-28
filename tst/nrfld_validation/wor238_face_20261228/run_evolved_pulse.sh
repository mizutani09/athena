#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor238_face_20261228"
root=${1:-"$base/evolved_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
binary=${WOR238_ATHENA:-"$repo/bin/athena"}
input=${WOR238_INPUT:-"$base/athinput.wor238_base"}
profile=${WOR238_PROFILE:-gaussian}
opacity=${WOR238_OPACITY:-0.625}
methods=${WOR238_METHODS:-'A B C D'}
width=${WOR238_WIDTH:-0.08}
kx=${WOR238_KX:-3}
ky=${WOR238_KY:-4}
end_time=${WOR238_END_TIME:-0.0004}
fixed_limiter=${WOR238_FIXED_LIMITER:-false}
force_one_third=${WOR238_FORCE_ONE_THIRD:-false}
unset WOR238_FACE_DUMP_DIR
for layout in block16 block8; do
  if [[ "$layout" == block16 ]]; then block=16; else block=8; fi
  for method in $methods; do
    run="$root/${layout}_${method}"
    mkdir -p "$run"
    mpirun -np 2 "$binary" -i "$input" -d "$run" \
      "job/problem_id=wor238_${layout}_${method}" \
      time/nlim=100 "time/tlim=$end_time" time/cfl_number=0.002 time/xorder=3 \
      mesh/nx1=32 mesh/nx2=16 mesh/nx3=16 \
      mesh/x1min=0 mesh/x1max=2 mesh/x2min=0 mesh/x2max=1 \
      mesh/x3min=0 mesh/x3max=1 \
      "meshblock/nx1=$block" "meshblock/nx2=$block" "meshblock/nx3=$block" \
      output1/dcycle=1 output2/dt=0.0001 output3/dt=0.0001 \
      problem/problem_type=wor238_trial "problem/wor238_profile=$profile" \
      problem/wor238_center=0.4 "problem/wor238_width=$width" \
      "problem/wor238_kx=$kx" "problem/wor238_ky=$ky" \
      problem/wor238_amplitude=0.6 problem/v0=0 \
      "problem/opacity_mass_coeff=$opacity" \
      "problem/force_lambda_one_third=$force_one_third" \
      nrfld/nr_threshold=1e-10 nrfld/threshold=1e-10 \
      "fld/fixed_flux_limiter=$fixed_limiter" "fld/wor238_face_method=$method" \
      > "$run/run.log" 2>&1
    if grep -q 'FATAL ERROR\|Newton-Raphson solve failed' "$run/run.log"; then
      echo "Run failed: $run" >&2
      exit 1
    fi
  done
done
