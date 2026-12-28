#!/usr/bin/env bash
# Verify that the implicit default selects exactly the explicit D face states.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor238_face_20261228"
root_parent=${1:-"$base/d_default_smoke"}
mkdir -p "$root_parent"
root=$(mktemp -d "$root_parent/run.XXXXXX")
sed '/^wor238_face_method[[:space:]]*=/d' \
  "$base/athinput.wor238_base" > "$root/input_no_method"
for mode in default explicit; do
  run="$root/$mode"
  mkdir -p "$run/faces"
  input="$root/input_no_method"
  if [[ "$mode" == explicit ]]; then input="$base/athinput.wor238_base"; fi
  WOR238_FACE_DUMP_DIR="$run/faces" mpirun -np 2 "$repo/bin/athena" \
    -i "$input" -d "$run" \
    job/problem_id=wor238_d_default \
    mesh/nx1=16 mesh/nx2=16 mesh/nx3=16 \
    mesh/x1min=0 mesh/x1max=1 mesh/x2min=0 mesh/x2max=1 \
    mesh/x3min=0 mesh/x3max=1 \
    meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
    time/nlim=1 time/tlim=0.01 time/xorder=2 \
    problem/problem_type=wor238_trial problem/wor238_kx=3 \
    problem/wor238_ky=4 problem/wor238_amplitude=0.4 \
    problem/wor238_phase=0.31 problem/v0=0 \
    problem/opacity_mass_coeff=3.490658503988659 \
    problem/force_lambda_one_third=false \
    nrfld/nr_threshold=1e-10 nrfld/threshold=1e-10 \
    fld/fixed_flux_limiter=false \
    > "$run/run.log" 2>&1
  grep -q '^\[FLD_FACE_CLOSURE\] method=D ' "$run/run.log"
  grep -q 'Terminating on cycle limit' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
done
for face in "$root/default/faces"/face_gid*.csv; do
  cmp "$face" "$root/explicit/faces/${face##*/}"
done
cmp "$root/default/wor238_d_default.hst" \
    "$root/explicit/wor238_d_default.hst"
echo "run directory: $root"
echo 'default and explicit D face states are byte-identical'
