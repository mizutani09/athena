#!/bin/bash
# Short 3D FLD layout pilot: 4^3 blocks, one block per rank, fixed source.
# Required: WOR227_BASE_ROOT, WOR227_3D_ROOT, WOR227_BUILD_JOB,
# WOR227_BLOCK_SIZE=16|32|64, WOR227_RUNNER_COMMIT.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_3d_layout
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
root=${WOR227_3D_ROOT:?}
build_job=${WOR227_BUILD_JOB:?}
block_size=${WOR227_BLOCK_SIZE:?}
case "$block_size" in
  16) cells=64; dt=1.0e-4 ;;
  32) cells=128; dt=5.0e-5 ;;
  64) cells=256; dt=2.5e-5 ;;
  *) echo "Unsupported block size $block_size" >&2; exit 2 ;;
esac
dt=${WOR227_DT:-$dt}
fgmres_restart=${WOR227_FGMRES_RESTART:-10}
fgmres_max_iterations=${WOR227_FGMRES_MAX_ITERATIONS:-300}
binary=$root/builds/$build_job/source/bin/athena
test -x "$binary"
job=$root/runs/block${block_size}_${SLURM_JOB_ID}
mkdir -p "$job"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles >/dev/null 2>&1
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
printf 'build_job=%s\nblock_size=%s\ncells_per_axis=%s\ndt=%s\nfgmres_restart=%s\nfgmres_max_iterations=%s\nrunner_commit=%s\njob_id=%s\n' \
  "$build_job" "$block_size" "$cells" "$dt" "$fgmres_restart" \
  "$fgmres_max_iterations" "${WOR227_RUNNER_COMMIT:?}" \
  "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$root/scripts/run_3d_layout_xd.sbatch" > "$job/runner.sha256"
sha256sum "$binary" > "$job/binary.sha256"

input=$base_root/source/inputs/radiation/athinput.nrfld_lis_performance_ideal_64
sha256sum "$input" > "$job/input.sha256"
awk '/^<output2>/{exit} {print}' "$input" > "$job/input.template"
sha256sum "$job/input.template" > "$job/effective_input.sha256"
args=("mesh/nx1=$cells" "mesh/nx2=$cells" "mesh/nx3=$cells"
  "meshblock/nx1=$block_size" "meshblock/nx2=$block_size"
  "meshblock/nx3=$block_size" "problem/dt=$dt"
  "nrfld/fgmres_restart=$fgmres_restart"
  "nrfld/fgmres_max_iterations=$fgmres_max_iterations"
  time/nlim=3 time/tlim=1e60)
printf '%q ' "${args[@]}" > "$job/runtime.args"
cd "$job"
srun --mpi=pmi2 --cpu-bind=cores -N1 -n64 --ntasks-per-node=64 \
  "$binary" -i input.template "${args[@]}" > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
test "$(grep -c '^\[NR\] status=converged' stdout.log)" -ge 3
sha256sum ./*.hst ./performance_rank*.json > "$job/output.sha256"
printf 'PASS\n' > "$job/complete"
