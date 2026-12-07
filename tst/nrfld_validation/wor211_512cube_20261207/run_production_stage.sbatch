#!/bin/bash
# Submit: sbatch run_production_stage.sbatch pulse_static|pulse_moving|static_equilibrium 0
# A wall-time exit writes a final restart and submits the next stage. Only
# termination at the unchanged physical tlim marks the case complete.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=20
#SBATCH --ntasks=2048
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=23:30:00
#SBATCH --job-name=wor211_512cube
#SBATCH --output=/work/mizutaniks/wor211_512cube_20261207/production_job_%j.out
set -euo pipefail
case_name=${1:?case name required}
stage=${2:?stage number required}
case "$case_name" in pulse_static|pulse_moving|static_equilibrium) ;; *) exit 2;; esac
[[ $stage =~ ^[0-9]+$ ]] || exit 2
athena_wall=06:30:00
next_slurm_time=08:00:00
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
root=/work/mizutaniks/wor211_512cube_20261207
case_dir=$root/production/$case_name
if [[ -f $case_dir/complete.txt ]]; then
  exit 0
fi
run=$case_dir/stage_$stage
if [[ -e $run/start.txt ]]; then
  echo "Refusing to overwrite a previous stage: $run" >&2
  exit 3
fi
mkdir -p "$run"
cd "$run"
date -Ins > start.txt
module list 2> modules.log
scontrol show job "$SLURM_JOB_ID" > slurm_job.txt
srun --mpi=pmi2 -n 2048 --ntasks-per-node=112 hostname \
  | sort | uniq -c > placement.txt
sha256sum "$root/bin/wor211" "$root/production.$case_name" \
  "$root/source_54494.tar.gz" > input_source_binary.sha256
cat > rank_wrapper.sh <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x rank_wrapper.sh
restart=()
if (( stage > 0 )); then
  previous=$((stage-1))
  mapfile -t files < <(find "$case_dir/stage_$previous" -maxdepth 1 \
    -name '*.final.rst' -type f -print)
  test "${#files[@]}" -eq 1
  restart=(-r "${files[0]}")
  sha256sum "${files[0]}" > restart_input.sha256
fi
srun --mpi=pmi2 --cpu-bind=cores -n 2048 --ntasks-per-node=112 \
  "$run/rank_wrapper.sh" "$root/bin/wor211" \
  -i "$root/production.$case_name" "${restart[@]}" -t "$athena_wall" \
  > stdout.log 2> stderr.log
date -Ins > end.txt
! grep -Eiq 'FATAL ERROR|Segmentation fault|accepted_relaxed|backtracking_exhausted' \
  stdout.log stderr.log
mapfile -t outputs < <(find . -maxdepth 1 -name '*.final.rst' -type f -print)
test "${#outputs[@]}" -eq 1
sha256sum "${outputs[0]}" > restart_output.sha256
if grep -q 'Terminating on time limit' stdout.log; then
  test "$(find . -maxdepth 1 -name '*.uov*.*.athdf' | wc -l)" -eq 1
  test "$(find . -maxdepth 1 -name '*.prim*.*.athdf' | wc -l)" -eq 1
  date -Ins > "$case_dir/complete.txt"
elif grep -q 'Terminating on wall-time limit' stdout.log; then
  next=$((stage+1))
  sbatch --time="$next_slurm_time" --job-name="wor211_${case_name}_s${next}" \
    --output="$root/production_${case_name}_s${next}_%j.out" \
    "$root/run_production_stage.sbatch" "$case_name" "$next" \
    > next_stage_submission.txt
else
  echo "Unexpected termination; no continuation submitted" >&2
  exit 4
fi
