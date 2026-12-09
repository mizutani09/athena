#!/bin/bash
# Same-node baseline/trial A1/B1/B2/A2: 256^3 cells, 64 ranks.
# Required: WOR227_BASE_ROOT, WOR227_3D_ROOT, WOR227_BUILD_JOB, WOR227_TRIAL_BUILD_JOB,
# WOR227_RUNNER_COMMIT.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_3d_layout_ab
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
root=${WOR227_3D_ROOT:?}
build_job=${WOR227_BUILD_JOB:?}
trial_build_job=${WOR227_TRIAL_BUILD_JOB:?}
baseline=$root/builds/$build_job/source/bin/athena
trial=$root/builds/$trial_build_job/source/bin/athena
test -x "$baseline"
test -x "$trial"
job=$root/smoother7_ab/$SLURM_JOB_ID
mkdir -p "$job"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
printf 'base_build_job=%s\ntrial_build_job=%s\nrunner_commit=%s\njob_id=%s\n' \
  "$build_job" "$trial_build_job" "${WOR227_RUNNER_COMMIT:?}" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$root/scripts/run_smoother7_ab_xd.sbatch" > "$job/runner.sha256"
sha256sum "$baseline" "$trial" > "$job/binary.sha256"

input=$base_root/source/inputs/radiation/athinput.nrfld_lis_performance_ideal_64
sha256sum "$input" > "$job/input.sha256"
awk '/^<output2>/{exit} {print}' "$input" > "$job/input.template"
sha256sum "$job/input.template" > "$job/effective_input.sha256"
for arm in A1 B1 B2 A2; do
  run_dir=$job/$arm
  mkdir -p "$run_dir"
  cp "$job/input.template" "$run_dir/input.template"
  if [[ $arm == A* ]]; then binary=$baseline; else binary=$trial; fi
  block=${WOR227_BLOCK_SIZE:-64}
  args=(mesh/nx1=256 mesh/nx2=256 mesh/nx3=256
    "meshblock/nx1=$block" "meshblock/nx2=$block" "meshblock/nx3=$block"
    problem/dt=1.0e-5 time/nlim=30 time/tlim=1e60
    nrfld/fgmres_restart=10 nrfld/fgmres_max_iterations=300)
  printf '%q ' "${args[@]}" > "$run_dir/runtime.args"
  sha256sum "$binary" > "$run_dir/binary.sha256"
  squeue -h -w "${SLURMD_NODENAME:?}" -o '%i %P %T %C' \
    > "$run_dir/coscheduled_before.txt"
  cd "$run_dir"
  srun --mpi=pmi2 --cpu-bind=cores -N1 -n64 --ntasks-per-node=64 \
    "$binary" -i input.template "${args[@]}" > stdout.log 2> stderr.log
  squeue -h -w "$SLURMD_NODENAME" -o '%i %P %T %C' \
    > "$run_dir/coscheduled_after.txt"
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(grep -c '^\[NR\] status=converged' stdout.log)" -ge 30
  sha256sum ./*.hst ./performance_rank*.json > "$run_dir/output.sha256"
done
printf 'PASS\n' > "$job/complete"
