#!/usr/bin/env bash
# Start 32 ranks from a 72-block checkpoint, then derefine to 16 blocks.
#SBATCH --job-name=wor199_zero_rst
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor199-followup-20261204/zero_restart_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_REGRID=1
ulimit -c 0
root=/work/mizutaniks/wor199-followup-20261204
binary="$root/amr-athena"
test "$(git -C "$root/source" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
sha256sum -c "$root/amr-build.sha256"
runroot="$root/zero_restart_${SLURM_JOB_ID}"
mkdir -p "$runroot"
base_job=${WOR199_ZERO_BASE_JOB:-355472}
printf 'source=%s\nbinary=%s\njob=%s\npartition=%s\n' \
  "$WOR199_SOURCE_SHA" "$(sha256sum "$binary")" "$SLURM_JOB_ID" \
  "$SLURM_JOB_PARTITION" > "$runroot/manifest.txt"
for preconditioner in mg jacobi; do
  checkpoint="$root/zero_block_${base_job}/${preconditioner}_16rank/output/nrfld_diff_amr_interface.00001.rst"
  test -r "$checkpoint"
  run="$runroot/$preconditioner"
  mkdir -p "$run/output"
  printf 'preconditioner=%s\ncheckpoint=%s\n' "$preconditioner" \
    "$(sha256sum "$checkpoint")" > "$run/settings.txt"
  cd "$run"
  code=0
  /usr/bin/time -f 'WALL_RSS %e %M' -o time.txt \
    srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 32 --ntasks-per-node=32 \
    "$binary" -r "$checkpoint" -d "$run/output" time/nlim=4 \
    > stdout.log 2> stderr.log || code=$?
  printf '%s\n' "$code" > status
  if grep -q 'There are fewer MeshBlocks than OpenMP threads\|no MeshBlock\|Too few mesh blocks' \
       stdout.log stderr.log; then
    printf 'EXPECTED CORE LIMIT %s after derefinement\n' "$preconditioner"
  elif (( code == 0 )) && grep -q 'Terminating on cycle limit' stdout.log; then
    printf 'PASS %s 32 ranks after derefinement\n' "$preconditioner"
  else
    printf 'UNEXPECTED %s code=%s\n' "$preconditioner" "$code"
    exit 1
  fi
done
