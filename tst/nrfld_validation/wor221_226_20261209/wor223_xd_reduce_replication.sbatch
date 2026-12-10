#!/usr/bin/env bash
# Reduce all completed WOR-223 90-step jobs after the replication chain.
# Submit after the 50-node reducer and final 104-node control succeed.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=wor223_reduce_rep
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/analysis_replication_20261210/reducer_%j.out
set -euo pipefail
root=/work/mizutaniks/wor221_226_20261209
analysis=$root/analysis_replication_20261210
cp "$0" "$analysis/job_script_${SLURM_JOB_ID}.sbatch"
scontrol show job "$SLURM_JOB_ID" > "$analysis/slurm_job_${SLURM_JOB_ID}.txt"
python3 "$analysis/wor223_analyze_replication_jobs.py" "$root/output" \
  > "$analysis/reducer_stdout_${SLURM_JOB_ID}.json" \
  2> "$analysis/reducer_stderr_${SLURM_JOB_ID}.log"
date -Ins > "$analysis/reducer_complete_${SLURM_JOB_ID}.txt"
