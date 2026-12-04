#!/usr/bin/env bash
# Submit 0.005-code-time checkpoint continuations after segment 1 is validated.
# Usage on XD: submit_wor119_exact_chain.sh FIRST_JOB_ID [LAST_SEGMENT]
set -euo pipefail
prior_id=${1:?give validated segment-1 job ID}
last_segment=${2:-20}
audit=/work/mizutaniks/wor91/fld_error_audit_20261204
script="$audit/wor119_candidate_exact_segment.sbatch"
for ((segment=2; segment<=last_segment; ++segment)); do
  previous=$((segment-1))
  restart="$audit/wor119_candidate_exact_segment${previous}_${prior_id}/out/wor119_fld_xd_baseline.final.rst"
  end=$(printf '0.%03d' "$((segment*5))")
  next_id=$(sbatch --parsable --dependency="afterok:${prior_id}" \
    --export="ALL,AUDIT_SEGMENT=${segment},AUDIT_TLIM=${end},AUDIT_RESTART=${restart}" \
    "$script")
  printf 'segment=%d job=%s tlim=%s restart=%s\n' "$segment" "$next_id" "$end" "$restart"
  prior_id=$next_id
done
