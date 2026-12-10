#!/usr/bin/env bash
# Reduce completed 1-/50-node 90-step weak-scaling rank records in place.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor223_reduce50
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/analysis_20261210/reduce50_%j.out
set -euo pipefail
root=/work/mizutaniks/wor221_226_20261209/analysis_20261210
cp "$0" "$root/job_script_${SLURM_JOB_ID}.sbatch"
scontrol show job "$SLURM_JOB_ID" > "$root/slurm_job_${SLURM_JOB_ID}.txt"
python3 "$root/wor223_analyze_weak_extension.py" \
  /work/mizutaniks/wor221_226_20261209/output \
  > "$root/reducer_stdout_${SLURM_JOB_ID}.json" \
  2> "$root/reducer_stderr_${SLURM_JOB_ID}.log"
date -Ins > "$root/reducer_complete_${SLURM_JOB_ID}.txt"
