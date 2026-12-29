#!/usr/bin/env bash
# Exact pre-shock right-going simple wave for fixed-lambda RHD.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base="$repo/tst/nrfld_validation/wor239_star_20261228"
nx1=${WOR239_NX1:-64}
amp=${WOR239_AMPLITUDE:-0.6}
erad0=${WOR239_ERAD0:-2.0}
tlim=${WOR239_TLIM:-0.05}
cfl=${WOR239_CFL:-0.08}
block_x1=${WOR239_BLOCK_X1:-4}
ranks=${WOR239_RANKS:-2}
transverse_n=${WOR239_TRANSVERSE_N:-4}
root=${1:-"$base/nonlinear_n${nx1}_runs"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
slice=$(python3 -c "print(0.5*$transverse_n/$nx1)")
width=$(python3 -c "print($transverse_n/$nx1)")
awk -v erad0="$erad0" '/^<fld>/{print; print "radiation_star_state = A";
  print "radiation_star_diagnostics = true";
  print "include_mixed_frame_terms = true";
  print "mixed_frame_transport = true"; next}
  /^<problem>/{print; print "wor239_acoustic = false";
  print "wor239_nonlinear_simple_wave = true";
  print "wor239_erad0 = " erad0; next} {print}' \
  "$repo/inputs/radiation/athinput.nrfld_sound" > "$root/input"
for mode in ${WOR239_MODES:-A B C}; do
  run="$root/$mode"
  mkdir -p "$run"
  extra=()
  if [[ ${WOR239_STRICT_ZERO:-0} == 1 ]]; then
    # Exact fixed-lambda hyperbolic reference: remove diffusion and absorption
    # while retaining the physical radiation force and mixed-frame work.
    extra+=(fld/cut_diff=true problem/kappa_P=0)
  fi
  mpirun -np "$ranks" "$repo/bin/athena" -i "$root/input" -d "$run" \
    job/problem_id="wor239_nonlinear_$mode" \
    "mesh/nx1=$nx1" "mesh/nx2=$transverse_n" "mesh/nx3=$transverse_n" \
    mesh/x2min=0 "mesh/x2max=$width" \
    mesh/x3min=0 "mesh/x3max=$width" \
    "meshblock/nx1=$block_x1" "meshblock/nx2=$block_x1" \
    "meshblock/nx3=$block_x1" \
    "output2/x2_slice=$slice" "output2/x3_slice=$slice" \
    "output3/x2_slice=$slice" "output3/x3_slice=$slice" \
    output2/dcycle=10000 output3/dcycle=10000 \
    "time/cfl_number=$cfl" "time/tlim=$tlim" time/nlim=10000 \
    "problem/amp=$amp" "problem/wor239_erad0=$erad0" \
    problem/kappa_P=1e-20 problem/kappa_R=1e20 \
    fld/include_radiation_force=true \
    "fld/radiation_star_state=$mode" "${extra[@]}" > "$run/run.log" 2>&1
  grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$run/run.log"
  grep -q 'Terminating on' "$run/run.log"
  if grep -q 'FATAL ERROR' "$run/run.log"; then exit 1; fi
  echo "$mode complete"
done
