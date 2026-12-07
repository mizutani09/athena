#!/bin/bash
# Submit after all three production cases have reached their physical tlim.
# Uses locally staged Python 3.9 h5py/numpy wheels on one XD2000 node.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=wor211_field_analysis
#SBATCH --output=/work/mizutaniks/wor211_512cube_20261207/field_analysis_%j.out
set -euo pipefail
root=/work/mizutaniks/wor211_512cube_20261207
for case_name in static_equilibrium pulse_static pulse_moving; do
  test -f "$root/production/$case_name/complete.txt"
done
out=$root/analysis_512cube
mkdir -p "$out"
date -Ins > "$out/start.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm_job.txt"
sha256sum "$root/analyze_512cube.py" "$root/pydeps/wheels39"/*.whl > "$out/analysis_environment.sha256"
sha256sum "$root/reference"/*summary.json > "$out/old_reference.sha256"
export PYTHONPATH=$root/pydeps/site39
/usr/bin/python3.9 "$root/analyze_512cube.py" \
  --static-pulse "$root/production/pulse_static/stage_1/wor211_pulse_static.uov_x_final.00000.athdf" \
  --moving-pulse "$root/production/pulse_moving/stage_1/wor211_pulse_moving.uov_x_final.00000.athdf" \
  --equilibrium "$root/production/static_equilibrium/stage_0/wor211_static_equilibrium.uov_final.00000.athdf" \
  --old-pulse-summary "$root/reference/old_pulse_512x4x4_summary.json" \
  --old-static-summary "$root/reference/old_static_64x64x4_summary.json" \
  --out "$out" --skip-plots > "$out/stdout.log" 2> "$out/stderr.log"
date -Ins > "$out/end.txt"
test -s "$out/summary_512cube.json"
test -s "$out/final_profiles_512cube.csv"
