#!/usr/bin/env bash
# Submit only after the four-case 512^3 pilot passes:
#   sbatch xd_512_production_stage.sbatch pulse_static_plm 0
# Repeat for static/moving and plm/wenomz. A stage resumes only its own case.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=20
#SBATCH --ntasks=2048
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=23:30:00
#SBATCH --job-name=wor224_mz_512
#SBATCH --output=/work/mizutaniks/wor224_wenomz_release_20261210/jobs/production_%j.out
set -euo pipefail
case_name=${1:?case name required}
stage=${2:?stage number required}
case "$case_name" in
  pulse_static_plm|pulse_static_wenomz|pulse_moving_plm|pulse_moving_wenomz) ;;
  *) echo "Invalid case $case_name" >&2; exit 2 ;;
esac
[[ $stage =~ ^[0-9]+$ ]] || exit 2
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
root=/work/mizutaniks/wor224_wenomz_release_20261210
case_dir=$root/production/$case_name
[[ ! -f $case_dir/complete.txt ]] || exit 0
run=$case_dir/stage_$stage
if [[ -e $run/start.txt ]]; then
  echo "Refusing to overwrite previous stage $run" >&2
  exit 3
fi
mkdir -p "$run"
cd "$run"
date -Ins > start.txt
module list 2> modules.log
scontrol show job "$SLURM_JOB_ID" > slurm_job.txt
srun --mpi=pmi2 -n 2048 --ntasks-per-node=112 hostname | sort | uniq -c > placement.txt
sha256sum "$root/bin/wor224_mz" "$root/inputs512/$case_name.input" "$root/source_ab8b4fb2.tar.gz" > input_source_binary.sha256
cat > rank_wrapper.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x rank_wrapper.sh
restart=()
if ((stage > 0)); then
  previous=$((stage-1))
  mapfile -t files < <(find "$case_dir/stage_$previous" -maxdepth 1 -type f -name '*.final.rst' -print)
  [[ ${#files[@]} -eq 1 ]]
  restart=(-r "${files[0]}")
  sha256sum "${files[0]}" > restart_input.sha256
fi
srun --mpi=pmi2 --cpu-bind=cores -n 2048 --ntasks-per-node=112 \
  "$run/rank_wrapper.sh" "$root/bin/wor224_mz" \
  -i "$root/inputs512/$case_name.input" "${restart[@]}" -t 06:30:00 \
  > stdout.log 2> stderr.log
date -Ins > end.txt
! grep -Eiq 'FATAL ERROR|Segmentation fault|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
mapfile -t outputs < <(find . -maxdepth 1 -type f -name '*.final.rst' -print)
[[ ${#outputs[@]} -eq 1 ]]
sha256sum "${outputs[0]}" > restart_output.sha256
if grep -q 'Terminating on time limit' stdout.log; then
  [[ $(find . -maxdepth 1 -type f -name '*.uov*.*.athdf' | wc -l) -eq 1 ]]
  [[ $(find . -maxdepth 1 -type f -name '*.prim*.*.athdf' | wc -l) -eq 1 ]]
  date -Ins > "$case_dir/complete.txt"
elif grep -q 'Terminating on wall-time limit' stdout.log; then
  next=$((stage+1))
  sbatch --time=08:00:00 --job-name="wor224_${case_name}_s${next}" \
    --output="$root/jobs/production_${case_name}_s${next}_%j.out" \
    "$root/xd_512_production_stage.sbatch" "$case_name" "$next" \
    > next_stage_submission.txt
else
  echo "Unexpected termination; no continuation submitted" >&2
  exit 4
fi
