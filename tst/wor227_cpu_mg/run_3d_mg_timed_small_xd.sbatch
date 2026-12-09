#!/bin/bash
# Short 128^3/8-rank MG timing diagnostic; instrumented source only.
# Required: WOR227_BASE_ROOT, WOR227_3D_ROOT, WOR227_BUILD_JOB,
# WOR227_BLOCK_SIZE=16|32|64, WOR227_RUNNER_COMMIT.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_mg_timed8
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
root=${WOR227_3D_ROOT:?}
build_job=${WOR227_BUILD_JOB:?}
block_size=${WOR227_BLOCK_SIZE:?}
blocks_per_axis=${WOR227_BLOCKS_PER_AXIS:-4}
case "$block_size:$blocks_per_axis" in
  64:2) dt=1.0e-5 ;;
  16:4) dt=1.0e-4 ;;
  32:4|16:8) dt=5.0e-5 ;;
  64:4|32:8) dt=2.5e-5 ;;
  *) echo "Unsupported layout $block_size:$blocks_per_axis" >&2; exit 2 ;;
esac
cells=$((block_size * blocks_per_axis))
dt=${WOR227_DT:-$dt}
nlim=${WOR227_NLIM:-3}
fgmres_restart=${WOR227_FGMRES_RESTART:-10}
fgmres_max_iterations=${WOR227_FGMRES_MAX_ITERATIONS:-300}
binary=$root/builds/$build_job/source/bin/athena
test -x "$binary"
job=$root/timed_small/block${block_size}_tile${blocks_per_axis}_${SLURM_JOB_ID}
mkdir -p "$job"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles >/dev/null 2>&1
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
printf 'build_job=%s\nblock_size=%s\nblocks_per_axis=%s\ncells_per_axis=%s\ndt=%s\nnlim=%s\nfgmres_restart=%s\nfgmres_max_iterations=%s\nrunner_commit=%s\njob_id=%s\n' \
  "$build_job" "$block_size" "$blocks_per_axis" "$cells" "$dt" "$nlim" "$fgmres_restart" \
  "$fgmres_max_iterations" "${WOR227_RUNNER_COMMIT:?}" \
  "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$root/scripts/run_3d_mg_timed_small_xd.sbatch" > "$job/runner.sha256"
sha256sum "$binary" > "$job/binary.sha256"
diagnostic=${WOR227_DIAGNOSTIC:-0}
if [[ $diagnostic == 1 ]]; then
  profiler=$base_root/runs/mpi_counts_360005/libwor227_mpi_counts.so
  test -f "$profiler"
  sha256sum "$profiler" > "$job/profiler.sha256"
  export LD_PRELOAD=$profiler
fi

input=$base_root/source/inputs/radiation/athinput.nrfld_lis_performance_ideal_64
sha256sum "$input" > "$job/input.sha256"
awk '/^<output2>/{exit} {print}' "$input" > "$job/input.template"
sha256sum "$job/input.template" > "$job/effective_input.sha256"
args=("mesh/nx1=$cells" "mesh/nx2=$cells" "mesh/nx3=$cells"
  "meshblock/nx1=$block_size" "meshblock/nx2=$block_size"
  "meshblock/nx3=$block_size" "problem/dt=$dt"
  "nrfld/fgmres_restart=$fgmres_restart"
  "nrfld/fgmres_max_iterations=$fgmres_max_iterations"
  "time/nlim=$nlim" time/tlim=1e60)
printf '%q ' "${args[@]}" > "$job/runtime.args"
cd "$job"
srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 --ntasks-per-node=8 \
  "$binary" -i input.template "${args[@]}" > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
test "$(grep -c '^\[NR\] status=converged' stdout.log)" -ge "$nlim"
if [[ $diagnostic == 1 ]]; then
  test "$(grep -c 'WOR227_MPI_COUNTS rank=' stderr.log)" -eq 64
  test "$(grep -c 'WOR227_MG_BOUNDARY rank=' stderr.log)" -ge 64
fi
sha256sum ./*.hst ./performance_rank*.json > "$job/output.sha256"
printf 'PASS\n' > "$job/complete"
