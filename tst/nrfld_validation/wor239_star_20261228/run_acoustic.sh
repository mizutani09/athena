#!/usr/bin/env bash
# Fixed-lambda small-amplitude right-going RHD acoustic diagnostic.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor239_star_20261228"
nx1=${WOR239_NX1:-32}
root=${1:-"$base/acoustic_n${nx1}_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
slice=$(python3 -c "print(2.0/$nx1)")
width=$(python3 -c "print(4.0/$nx1)")
awk '/^<fld>/{print; print "radiation_star_state = A";
  print "radiation_star_diagnostics = true";
  print "include_mixed_frame_terms = true";
  print "mixed_frame_transport = true"; next}
  /^<problem>/{print; print "wor239_acoustic = true";
  print "wor239_erad0 = 0.2"; next} {print}' \
  "$repo/inputs/radiation/athinput.nrfld_sound" > "$root/input"
for mode in ${WOR239_MODES:-A B C}; do
  run="$root/$mode"
  mkdir -p "$run"
  mpirun -np 2 "$repo/bin/athena" -i "$root/input" -d "$run" \
    job/problem_id="wor239_acoustic_$mode" \
    "mesh/nx1=$nx1" mesh/nx2=4 mesh/nx3=4 \
    mesh/x2min=0 "mesh/x2max=$width" \
    mesh/x3min=0 "mesh/x3max=$width" \
    meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
    "output2/x2_slice=$slice" "output2/x3_slice=$slice" \
    "output3/x2_slice=$slice" "output3/x3_slice=$slice" \
    output2/dcycle=10000 output3/dcycle=10000 \
    time/cfl_number=0.1 time/tlim=0.1 time/nlim=10000 \
    problem/wor239_acoustic=true problem/wor239_erad0=0.2 \
    problem/amp=1e-5 problem/kappa_P=1e-20 problem/kappa_R=1e16 \
    fld/include_radiation_force=true \
    fld/include_mixed_frame_terms=true fld/mixed_frame_transport=true \
    "fld/radiation_star_state=$mode" > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
  echo "$mode complete"
done
