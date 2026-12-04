#!/usr/bin/env bash
# Submit 0.003-code-time or other short exact-layout continuation intervals.
# Usage: script VALID_JOB_ID VALID_RESTART ABS_TIME_MILLI STEP_MILLI
set -euo pipefail
prior_job=${1:?validated previous job ID}
restart=${2:?validated previous final.rst}
start_milli=${3:?validated prior absolute time in 0.001 code units}
step_milli=${4:?positive interval in 0.001 code units}
[[ $start_milli =~ ^[0-9]+$ && $step_milli =~ ^[0-9]+$ ]]
(( start_milli < 100 && step_milli > 0 ))
audit=/work/mizutaniks/wor91/fld_error_audit_20261204
script="$audit/wor119_candidate_exact_segment.sbatch"
test -f "$restart"
segment=1
current=$start_milli
while (( current < 100 )); do
  end=$((current+step_milli))
  if (( end > 100 )); then end=100; fi
  label=$(printf 'short%02d' "$segment")
  tlim=$(printf '0.%03d' "$end")
  next=$(sbatch --parsable --dependency="afterok:${prior_job}" \
    --export="ALL,AUDIT_SEGMENT=${label},AUDIT_TLIM=${tlim},AUDIT_RESTART=${restart}" \
    "$script")
  printf 'label=%s job=%s tlim=%s restart=%s\n' "$label" "$next" "$tlim" "$restart"
  prior_job=$next
  restart="$audit/wor119_candidate_exact_segment${label}_${next}/out/wor119_fld_xd_baseline.final.rst"
  current=$end
  ((segment+=1))
done
