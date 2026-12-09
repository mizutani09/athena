#!/usr/bin/env bash
# Submit with: sbatch --dependency=afterok:360355 analyze_after_full.sbatch
# Postprocesses the successful 16-case XD full run without repeating physics.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor224_matrix_analysis
#SBATCH --output=/work/mizutaniks/wor224_recon_rk_matrix_20261209/jobs/analyze_full_%j.out
set -euo pipefail
root=/work/mizutaniks/wor224_recon_rk_matrix_20261209
run=$root/output/full_overlay_job360355
out=$root/analysis/full_overlay_job360355
code=$root/analysis_code
test -s "$run/complete.txt"
mkdir -p "$out"
cp "$0" "$out/job_script.sbatch"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm_job.txt"
sha256sum "$code/wor224_analyze_pulse.py" \
          "$code/wor224_recon_rk_matrix/analyze_matrix.py" > "$out/analysis_code.sha256"
export MPLCONFIGDIR="$out/matplotlib_config"
/home/mizutaniks/.conda/envs/py311env/bin/python \
  "$code/wor224_recon_rk_matrix/analyze_matrix.py" "$run" "$out" \
  > "$out/analysis_stdout.log" 2> "$out/analysis_stderr.log"
test -s "$out/wor224_recon_rk_matrix_metrics.csv"
test -s "$out/wor224_recon_rk_matrix_residuals.pdf"
date -Ins > "$out/complete.txt"
