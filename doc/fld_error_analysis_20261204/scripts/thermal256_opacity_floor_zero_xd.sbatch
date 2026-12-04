#!/usr/bin/env bash
# N256 cell-average thermal A/B continuation: zero Rosseland opacity floor.
# Submit only after the 12-rank WOR-119 exact-layout chain completes.
#SBATCH --job-name=fld_thermal256_chi0
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/thermal256_opacity_floor_zero_%j.out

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
binary="$audit/thermal128_average_src/bin/athena"
input="$audit/thermal256_opacity_floor_zero.input"
run="$audit/thermal256_opacity_floor_zero_${SLURM_JOB_ID}"
mkdir -p "$run/out"
sha256sum "$binary" "$input" "$audit/thermal128_ghost_source.tar.gz" \
  "$audit/thermal_cell_average_init_diagnostic.patch" > "$run/inputs.sha256"
cd "$run"
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$binary" -i "$input" -d "$run/out" > "$run/run.log" 2>&1
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/thermal256_opacity_floor_zero.full3d.00001.athdf"
printf 'validated=yes\n' > "$run/result.txt"
