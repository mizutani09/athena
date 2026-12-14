#!/bin/bash -l
#SBATCH --partition=M-large-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=24:00:00
#SBATCH --job-name=collapse_resume_c11130
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/production/resume-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
chain="$root/production"
gate="$root/opacity_gate/c11130_job_364509"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
expected_restart_sha=7c3f5797ae8b13ef29920d66353529994011b5e5690114f4470c2202a0530639

# The 100-cycle isolated test is a prerequisite; afterany avoids leaving the
# production chain stuck on a scheduler/MPI exit code with no numerical result.
if [[ $(cat "$gate/status.txt" 2>/dev/null || true) != 'PASS cycle=11230 active-cell guard' ]] \
  || [[ $(cat "$gate/opacity_diagnostics.txt" 2>/dev/null || true) \
    != 'FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 negative_results=0 zero_results=0 nonfinite_results=0' ]]; then
  echo 'STOP c11130 isolated gate did not pass cleanly'
  exit 1
fi
[[ $(cat "$chain/state.txt") == '10630 13 43' ]]
[[ -s "$chain/failure.txt" ]]
[[ ! -e "$chain/SECOND_CORE_CANDIDATE" ]]
[[ $(python3 "$reader" "$chain/output/collapse_rerun.final.rst" --field cycle) == 11130 ]]
[[ $(sha256sum "$chain/output/collapse_rerun.final.rst" | awk '{print $1}') == "$expected_restart_sha" ]]
[[ $(python3 "$reader" "$chain/previous_segment_start.rst" --field cycle) == 10630 ]]

{
  date -Is
  echo 'reviewed_c11130=accepted active cells inside opacity table on every cycle'
  echo 'diagnostic_364317=first transient lookup T=4.868 K below table Tmin=5 K at cycle about 10887'
  echo 'isolated_gate_364509=PASS c11130 to c11230 with zero clamped lookups'
  sha256sum "$chain/output/collapse_rerun.final.rst" \
    "$chain/previous_segment_start.rst" "$gate/output/collapse_c11130_gate.final.rst" "$0"
  cat "$chain/failure.txt"
} > "$chain/provenance/c11130_reconciliation_job_${SLURM_JOB_ID}.txt"
mv "$chain/failure.txt" "$chain/failure_363799_opacity_reviewed_$(date +%Y%m%d_%H%M%S).archived.txt"
printf '11130 13 44\n' > "$chain/state.txt.tmp"
mv -f "$chain/state.txt.tmp" "$chain/state.txt"
echo "RECONCILE_C11130 job=$SLURM_JOB_ID prior_segment=43 reviewed_transient_clamp=464" \
  | tee -a "$chain/status.log"
exec bash "$chain/collapse_secondcore_chain_v3.sbatch"
