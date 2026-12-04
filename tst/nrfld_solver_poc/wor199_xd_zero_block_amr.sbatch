#!/usr/bin/env bash
# Coupled 3D AMR: after derefinement 16 blocks are spread over 32 ranks.
#SBATCH --job-name=wor199_zero_amr
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor199-followup-20261204/zero_%j.log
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
source_dir="$root/source"
binary="$root/amr-athena"
input="$root/wor199-xd-followup-coupled-amr.in"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
sha256sum -c "$root/amr-build.sha256"
test -r "$input"
runroot="$root/zero_block_${SLURM_JOB_ID}"
mkdir -p "$runroot"
printf 'source=%s\nbinary=%s\ninput=%s\njob=%s\npartition=%s\nregrid=%s\n' \
  "$WOR199_SOURCE_SHA" "$(sha256sum "$binary")" "$(sha256sum "$input")" \
  "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$ATHENA_NRFLD_EXPERIMENTAL_REGRID" \
  > "$runroot/manifest.txt"
failures=0
for preconditioner in mg jacobi; do
  for ranks in 16 32; do
    run="$runroot/${preconditioner}_${ranks}rank"
    mkdir -p "$run/output"
    cp "$input" "$run/athinput"
    if [[ "$preconditioner" == jacobi ]]; then
      printf '\n<nrfld>\nlinear_preconditioner = jacobi\npost_schur_smooth = 4\n' \
        >> "$run/athinput"
    fi
    printf 'preconditioner=%s\nranks=%s\ninput=%s\n' \
      "$preconditioner" "$ranks" "$(sha256sum "$run/athinput")" \
      > "$run/settings.txt"
    cd "$run"
    code=0
    /usr/bin/time -f 'WALL_RSS %e %M' -o time.txt \
      srun --mpi=pmi2 --cpu-bind=cores -N 1 -n "$ranks" \
      --ntasks-per-node="$ranks" "$binary" -i athinput -d output \
      > stdout.log 2> stderr.log || code=$?
    printf '%s\n' "$code" > status
    if (( code != 0 )) || ! grep -q 'Terminating on cycle limit' stdout.log \
       || grep -q 'FATAL ERROR' stdout.log stderr.log; then
      printf 'FAILED %s ranks=%s code=%s\n' "$preconditioner" "$ranks" "$code"
      failures=$((failures+1))
    else
      printf 'PASS %s ranks=%s\n' "$preconditioner" "$ranks"
    fi
  done
done
printf '%s\n' "$failures" > "$runroot/failures"
exit "$((failures != 0))"
