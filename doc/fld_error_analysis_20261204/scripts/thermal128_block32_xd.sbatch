#!/usr/bin/env bash
# N128 block-size control using the isolated ghost-opacity diagnostic.
#SBATCH --job-name=fld_thermal128_b32
#SBATCH --account=a
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/thermal128_block32_%j.out

set -euo pipefail
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module use /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load umf/1.0.2 PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
for var in CPATH LIBRARY_PATH LD_LIBRARY_PATH; do
  IFS=: read -r -a entries <<< "${!var:-}"
  filtered=()
  for entry in "${entries[@]}"; do
    case "$entry" in /work/opt/local/miniconda3/*) ;; *) filtered+=("$entry") ;; esac
  done
  export "$var=$(IFS=:; printf '%s' "${filtered[*]}")"
done
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so

audit=/work/mizutaniks/wor91/fld_error_audit_20261204
binary="$audit/thermal128_ghost_src/bin/athena"
input="$audit/thermal128_block32.input"
run="$audit/thermal128_block32_${SLURM_JOB_ID}"
mkdir -p "$run/out"
sha256sum "$binary" "$input" "$audit/thermal128_ghost_source.tar.gz" > "$run/inputs.sha256"
cd "$run"
set +e
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$binary" -i "$input" -d "$run/out" \
  job/problem_id=thermal128_block32 time/nlim=200 > "$run/run.log" 2>&1
raw=$?
set -e
printf 'raw_srun_exit=%s\n' "$raw" > "$run/result.txt"
test "$raw" -eq 0
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/thermal128_block32.hst"
test -f "$run/out/thermal128_block32.full3d.00001.athdf"
printf 'validated=yes\n' >> "$run/result.txt"
