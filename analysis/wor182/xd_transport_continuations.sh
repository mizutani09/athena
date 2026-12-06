#!/bin/bash
set -euo pipefail
case_id=${1:?nor_l1, nor_l2, nor_box1800, or rot}
phase=${2:-smoke}
export WOR182_REPOSITORY=/home/mizutaniks/simulation/athena-wor182-thermal-budget
export WOR182_ATHENA_SHA256=${THERMAL_BINARY_SHA:?pin validated build digest}
export WOR182_RESTART_INPUT_OVERLAY=false WOR182_CFL=0.3 WOR182_NLIM=-1
export WOR182_FGMRES_RESTART=40 WOR182_FGMRES_MAX_ITERATIONS=400
export WOR182_SURFACE_REFINEMENT_LEVEL=1 WOR182_SURFACE_REFINEMENT_USE_TRACER=true
export WOR182_RESTART_DCYCLE=500 WOR182_HISTORY_DCYCLE=5
export WOR182_TARGET_TIME=9401.2062
smoke_time=4703
case "$case_id" in
  outer_coupling) parent=m8_nor_outer_coupling_long_20261206_tabulated_eos_357128 ;;
  rebuilt_surface)
    parent=m8_nor_radiative_surface_long_20261206_tabulated_eos_357130
    export WOR182_REBUILD_RADIATIVE_SURFACE=true ;;
  nor_l1) parent=m8_nor_root32_Lon_long_20261206_tabulated_eos_cfl0p3_t4700p6031_356832 ;;
  nor_l2)
    parent=m8_nor_surface_l2_long_20261206_tabulated_eos_356842
    export WOR182_SURFACE_REFINEMENT_LEVEL=2 ;;
  nor_box1800) parent=m8_nor_matched_box_long_20261206_tabulated_eos_356840 ;;
  rot)
    parent=m8_rot_root32_Lon_long_20261206_tabulated_eos_cfl0p3_t9401p2062_356833
    export WOR182_TARGET_TIME=14101.8093
    smoke_time=9404 ;;
  *) exit 2 ;;
esac
export WOR182_RESTART=/work/mizutaniks/wor182/$parent/mesa_scf_rsg_corecut7p00_q025_corot_fld4wz_l3_tabulated.final.rst
export WOR182_MODEL_TAG=m8_transport_${case_id}_${phase}_20261206
case "$phase" in
  smoke)
    export WOR182_TARGET_TIME=$smoke_time WOR182_HISTORY_DCYCLE=1
    opts=(--partition="${WOR182_SMOKE_PARTITION:-M-debug}" --nodes=1 --ntasks=56 --time=00:15:00) ;;
  baseline)
    export WOR182_REPOSITORY=/home/mizutaniks/simulation/athena-wor182-restart-independent-io
    export WOR182_ATHENA_SHA256=6615c99853f5fb45c22dc87f795ecd47a54150d50daf435f97c4dec2a9a983b0
    export WOR182_TARGET_TIME=$smoke_time WOR182_HISTORY_DCYCLE=1
    opts=(--partition="${WOR182_SMOKE_PARTITION:-M-debug}" --nodes=1 --ntasks=56 --time=00:15:00) ;;
  long)
    export WOR182_PREFLIGHT_JOB=${3:?successful matching preflight ID}
    opts=(--partition=M-bulk-a --nodes=2 --ntasks=112 --time=06:00:00) ;;
  *) exit 2 ;;
esac
sbatch --parsable "${opts[@]}" --job-name="w182_flux_${case_id}" \
  "$WOR182_REPOSITORY/analysis/wor182/xd_q025_corot_tabulated_eos_restart_gate.sh"
