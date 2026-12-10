#!/usr/bin/env bash
# Submit when all four WOR-224 512^3 production cases have complete.txt.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=wor224_mz_analysis
#SBATCH --output=/work/mizutaniks/wor224_wenomz_release_20261210/jobs/analysis_%j.out
set -euo pipefail
root=/work/mizutaniks/wor224_wenomz_release_20261210
for case_name in pulse_static_plm pulse_moving_plm pulse_static_wenomz pulse_moving_wenomz; do
  [[ -f $root/production/$case_name/complete.txt ]]
done
field() {
  local case_name=$1
  local files=()
  mapfile -t files < <(find "$root/production/$case_name" -type f -name '*.uov_x_final.*.athdf' -print)
  [[ ${#files[@]} -eq 1 ]]
  printf '%s' "${files[0]}"
}
out=$root/analysis_512
mkdir -p "$out"
date -Ins > "$out/start.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm_job.txt"
sha256sum "$root/analyze_512_mz.py" "$root/pulse512_reference.py" > "$out/analysis_code.sha256"
export PYTHONPATH=/work/mizutaniks/wor211_512cube_20261207/pydeps/site39
/usr/bin/python3.9 "$root/analyze_512_mz.py" \
  --static-plm "$(field pulse_static_plm)" \
  --moving-plm "$(field pulse_moving_plm)" \
  --static-wenomz "$(field pulse_static_wenomz)" \
  --moving-wenomz "$(field pulse_moving_wenomz)" \
  --out "$out" --skip-plots > "$out/stdout.log" 2> "$out/stderr.log"
date -Ins > "$out/end.txt"
[[ -s $out/summary_512_plm_wenomz.json ]]
[[ -s $out/profile_512_plm.csv ]]
[[ -s $out/profile_512_wenomz.csv ]]
