#!/usr/bin/env bash
# Submit a full-layout single-dependency reversal from t=0 to t=0.1.
# Usage: script AFTER_JOB_ID. No job may overlap the preceding 12-rank audit chain.
set -euo pipefail
prior_job=${1:?provide the last already submitted audit job ID}
[[ $prior_job =~ ^[0-9]+$ ]]
audit=/work/mizutaniks/wor91/fld_error_audit_20261204
script="$audit/wor119_send_only_full_segment.sbatch"
test -f "$script"
test -f "$audit/wor119_old_send_only_src/bin/athena"
test -f "$audit/wor119_old_send_only.patch"
test -f "$audit/wor119_fld_baseline_checkpoint.input"
restart=
current=0
segment=1
while (( current < 100 )); do
  end=$((current + 3))
  if (( end > 100 )); then end=100; fi
  label=$(printf '%02d' "$segment")
  tlim=$(printf '0.%03d' "$end")
  dependency="afterok:$prior_job"
  if (( segment == 1 )); then dependency="afterany:$prior_job"; fi
  next=$(sbatch --parsable --dependency="$dependency" \
    --export="ALL,AUDIT_SEGMENT=$label,AUDIT_TLIM=$tlim,AUDIT_RESTART=$restart" \
    "$script")
  printf 'segment=%s job=%s tlim=%s dependency=%s restart=%s\n' \
    "$label" "$next" "$tlim" "$dependency" "${restart:-none}"
  prior_job=$next
  restart="$audit/wor119_send_only_full_segment${label}_${next}/out/wor119_fld_xd_baseline.final.rst"
  current=$end
  ((segment += 1))
done
