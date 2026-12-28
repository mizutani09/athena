#!/usr/bin/env bash
# Exact stationary gas+radiation pressure balance, independent diagnostic build.
set -euo pipefail
script_repo=$(cd "$(dirname "$0")/../../.." && pwd)
repo=${WOR239_STATIC_REPO:-$script_repo}
root=${1:-"$script_repo/tst/nrfld_validation/wor239_star_20261228/static_bc_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
tlim=${WOR239_STATIC_TLIM:-18.8884724652487}
nx=${WOR239_STATIC_NX:-64}
awk '/^<fld>/{print; print "radiation_star_state = B";
  print "mixed_frame_transport = true"; next} {print}' \
  "$repo/inputs/radiation/athinput.nrfld_static_equilibrium" > "$root/input"
for mode in B C; do
  run="$root/$mode"
  mkdir -p "$run"
  mpirun -np 2 "$repo/bin/athena" \
    -i "$root/input" -d "$run" \
    "job/problem_id=wor239_static_${mode}" \
    "mesh/nx1=$nx" "mesh/nx2=$nx" mesh/nx3=4 \
    meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
    time/cfl_number=0.03 "time/tlim=$tlim" time/nlim=200000 \
    time/ncycle_out=1000 output1/dcycle=10 \
    nrfld/nr_threshold=1e-10 nrfld/threshold=1e-10 \
    "output2/dt=$tlim" "output3/dt=$tlim" \
    fld/include_radiation_force=true \
    fld/include_mixed_frame_terms=true fld/mixed_frame_transport=true \
    "fld/radiation_star_state=$mode" \
    > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on time limit' "$run/run.log"
  printf '%s complete\n' "$mode"
done
