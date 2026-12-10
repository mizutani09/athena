#!/usr/bin/env bash
# One M-debug node, one case per job. Continue from restarts and chain the
# eight matched static/v1 cases without altering the published solver defaults.
# Submit only stage 0 of the first case:
#   sbatch xd_512x8x8_stage.sbatch static_plm 0
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor224_pulse_512x8
#SBATCH --output=/work/mizutaniks/wor224_wenomz_release_20261210/jobs/run512x8_%j.out
set -euo pipefail
case_name=${1:?case required}
stage=${2:?stage required}
cases=(static_plm v1_moving_plm static_ppm3f v1_moving_ppm3f
       static_wenoz v1_moving_wenoz static_wenomz v1_moving_wenomz)
index=-1
for i in "${!cases[@]}"; do
  if [[ "${cases[$i]}" == "$case_name" ]]; then index=$i; break; fi
done
((index >= 0)) || { echo "unsupported case: $case_name" >&2; exit 2; }
[[ $stage =~ ^[0-9]+$ ]] || exit 2
((stage < 50)) || { echo "stage limit exceeded" >&2; exit 2; }
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor224_wenomz_release_20261210
grep -q '^file_type = rst$' "$root/inputs512x8x8/$case_name.input" || {
  echo "restart output is not configured for $case_name" >&2; exit 3;
}
case_dir=$root/run512x8x8/$case_name
[[ ! -e $case_dir/complete.txt ]] || exit 0
run=$case_dir/stage_$stage
[[ ! -e $run/start.txt ]] || { echo "refusing to overwrite $run" >&2; exit 3; }
mkdir -p "$run"
cd "$run"
date -Ins > start.txt
module list 2> modules.log
scontrol show job "$SLURM_JOB_ID" > slurm_job.txt
sha256sum "$root/bin/wor224_mz" "$root/inputs512x8x8/$case_name.input" > input_binary.sha256
restart=()
if ((stage > 0)); then
  previous=$((stage-1))
  mapfile -t files < <(find "$case_dir/stage_$previous" -maxdepth 1 -type f -name '*.final.rst' -print)
  [[ ${#files[@]} -eq 1 ]] || { echo "missing previous restart" >&2; exit 3; }
  restart=(-r "${files[0]}")
  sha256sum "${files[0]}" > restart_input.sha256
fi
cat > rank_wrapper.sh <<'SH'
#!/usr/bin/env bash
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x rank_wrapper.sh
srun --mpi=pmi2 --cpu-bind=cores -n 64 --ntasks-per-node=64 \
  "$run/rank_wrapper.sh" "$root/bin/wor224_mz" \
  -i "$root/inputs512x8x8/$case_name.input" "${restart[@]}" \
  -t 00:12:00 > stdout.log 2> stderr.log
date -Ins > end.txt
! grep -Eiq 'FATAL ERROR|Segmentation fault|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
mapfile -t outputs < <(find . -maxdepth 1 -type f -name '*.final.rst' -print)
[[ ${#outputs[@]} -eq 1 ]] || { echo "expected one final restart" >&2; exit 4; }
sha256sum "${outputs[0]}" > restart_output.sha256
if grep -q 'Terminating on time limit' stdout.log; then
  date -Ins > "$case_dir/complete.txt"
  if ((index + 1 < ${#cases[@]})); then
    next=${cases[$((index+1))]}
    sbatch --job-name="wor224_512x8_$next" \
      --output="$root/jobs/run512x8_${next}_%j.out" \
      "$root/xd_512x8x8_stage.sbatch" "$next" 0 > next_case_submission.txt
  else
    date -Ins > "$root/run512x8x8/all_complete.txt"
  fi
elif grep -q 'Terminating on wall-time limit' stdout.log; then
  next=$((stage+1))
  sbatch --job-name="wor224_512x8_${case_name}_s${next}" \
    --output="$root/jobs/run512x8_${case_name}_s${next}_%j.out" \
    "$root/xd_512x8x8_stage.sbatch" "$case_name" "$next" > next_stage_submission.txt
else
  echo "unexpected termination; continuation not submitted" >&2
  exit 4
fi
