#!/usr/bin/env bash
# Validate 1/50-node measurements after replacement allocations terminate.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=wor223_reduce50rep
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/analysis_replication_20261210/reduce50rep_%j.out
set -euo pipefail
root=/work/mizutaniks/wor221_226_20261209
analysis=$root/analysis_replication_20261210
mkdir -p "$analysis/50_raw"
for id in 359880 361113 361831 362236 362238; do
  d=$root/output/wor223_weak_90step_n1_$id
  test -d "$d" && ln -sfn "$d" "$analysis/50_raw/$(basename "$d")"
done
for id in 360020 360021 361830 362235 362237; do
  d=$root/output/wor223_weak_90step_n50_$id
  test -d "$d" && ln -sfn "$d" "$analysis/50_raw/$(basename "$d")"
done
cp "$0" "$analysis/reduce50rep_job_script_${SLURM_JOB_ID}.sbatch"
scontrol show job "$SLURM_JOB_ID" > "$analysis/reduce50rep_slurm_job_${SLURM_JOB_ID}.txt"
python3 "$analysis/wor223_analyze_replication_jobs.py" "$analysis/50_raw" \
  > "$analysis/reduce50rep_stdout_${SLURM_JOB_ID}.json" \
  2> "$analysis/reduce50rep_stderr_${SLURM_JOB_ID}.log"
cp "$analysis/wor223_replication_results/wor223_weak_runs_90step.csv" \
  "$analysis/50_validated_runs_20261211.csv"
date -Ins > "$analysis/reduce50rep_complete_${SLURM_JOB_ID}.txt"
