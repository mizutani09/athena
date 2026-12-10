#!/usr/bin/env bash
# Validate completed runs from the timed-out 50-node job and its 1-node control.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor223_partial
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/analysis_replication_20261210/focused_%j.out
set -euo pipefail
root=/work/mizutaniks/wor221_226_20261209
analysis=$root/analysis_replication_20261210
mkdir -p "$analysis/focused_raw"
ln -sfn "$root/output/wor223_weak_90step_n50_361830" "$analysis/focused_raw/wor223_weak_90step_n50_361830"
ln -sfn "$root/output/wor223_weak_90step_n1_361831" "$analysis/focused_raw/wor223_weak_90step_n1_361831"
cp "$0" "$analysis/focused_job_script_${SLURM_JOB_ID}.sbatch"
scontrol show job "$SLURM_JOB_ID" > "$analysis/focused_slurm_job_${SLURM_JOB_ID}.txt"
python3 "$analysis/wor223_analyze_replication_jobs.py" "$analysis/focused_raw" \
  > "$analysis/focused_stdout_${SLURM_JOB_ID}.json" \
  2> "$analysis/focused_stderr_${SLURM_JOB_ID}.log"
cp "$analysis/wor223_replication_results/wor223_weak_runs_90step.csv" \
  "$analysis/focused_validated_runs_20261211.csv"
date -Ins > "$analysis/focused_complete_${SLURM_JOB_ID}.txt"
