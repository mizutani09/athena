#!/bin/bash
set -euo pipefail
mode=${1:?baseline, deeper_search, no_mixed_source, or thermal_relax}
phase=${2:-smoke}
export WOR182_REPOSITORY=/home/mizutaniks/simulation/athena-wor182-common-solver-port
export WOR182_ATHENA_SHA256=${COMMON_PORT_BINARY_SHA:?verified build hash}
export WOR182_MIXED_LEDGER_LIMIT=4
export WOR182_RESTART_INPUT_OVERLAY=false WOR182_CFL=0.3 WOR182_NLIM=-1
export WOR182_FGMRES_RESTART=40 WOR182_FGMRES_MAX_ITERATIONS=400
export WOR182_SURFACE_REFINEMENT_LEVEL=1 WOR182_SURFACE_REFINEMENT_USE_TRACER=true
export WOR182_HISTORY_DCYCLE=1 WOR182_RESTART_DCYCLE=200
export WOR182_REBUILD_RADIATIVE_SURFACE=true
export WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_PEAK=0.2
export WOR182_RESTART=/work/mizutaniks/wor182/m8_nor_superad_02_aligned_long_20261206_tabulated_eos_357315/mesa_scf_rsg_corecut7p00_q025_corot_fld4wz_l3_tabulated.00074.rst
export WOR182_TARGET_TIME=3080
case "$mode" in
 baseline|baseline112) ;;
 deeper_search) export WOR182_NR_BACKTRACK_MAX=12 WOR182_NR_MIN_STEP_SCALE=1.0e-6 ;;
 no_mixed_source) export WOR182_MIXED_FRAME_TERMS=false ;;
 thermal_relax|budget_cfl03|budget_cfl015|budget_no_mixed|budget_positive)
   export WOR182_REBUILD_RADIATIVE_SURFACE=false
   export WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_PEAK=0
   export WOR182_RESTART=/work/mizutaniks/wor182/m8_transport_outer_coupling_long_20261206_tabulated_eos_cfl0p3_t9401p2062_357310/mesa_scf_rsg_corecut7p00_q025_corot_fld4wz_l3_tabulated.final.rst
   export WOR182_TARGET_TIME=9404
   if [[ "$mode" == budget_* ]]; then
     export WOR182_TARGET_TIME=9448.212231
     [[ "$mode" != budget_cfl015 ]] || export WOR182_CFL=0.15
     [[ "$mode" != budget_no_mixed ]] || export WOR182_MIXED_FRAME_TERMS=false
     [[ "$mode" != budget_positive ]] || export WOR182_EXPLICIT_POSITIVITY_DIAGNOSTICS=true
   fi ;;
 *) exit 2 ;;
esac
export WOR182_MODEL_TAG=m8_common_${mode}_${phase}_20261207
options=(--partition=M-debug --nodes=1 --ntasks=56 --time=00:15:00)
if [[ "$mode" == baseline112 ]]; then
  options=(--partition=M-test-a --nodes=2 --ntasks=112 --time=00:30:00)
fi
if [[ "$phase" == long ]]; then
  [[ "$mode" == thermal_relax ]] || exit 2
  export WOR182_PREFLIGHT_JOB=${3:?completed preflight}
  export WOR182_TARGET_TIME=18802.4124 WOR182_HISTORY_DCYCLE=5
  options=(--partition=M-bulk-a --nodes=2 --ntasks=112 --time=12:00:00)
fi
sbatch --parsable "${options[@]}" --job-name="w182_${mode}" \
 "$WOR182_REPOSITORY/analysis/wor182/xd_q025_corot_tabulated_eos_restart_gate.sh"
