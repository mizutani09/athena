#!/usr/bin/env bash
# Backup exact-layout N1024 continuation from the validated t=0.01 checkpoint.
#SBATCH --job-name=fld_shock_exact_long
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/wor119_exact_long_%j.out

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
binary="$audit/wor119_candidate_src/bin/athena"
input="$audit/wor119_fld_baseline_checkpoint.input"
restart="$audit/wor119_candidate_exact_segment2_355991/out/wor119_fld_xd_baseline.final.rst"
run="$audit/wor119_candidate_exact_long_${SLURM_JOB_ID}"
test -f "$restart"
mkdir -p "$run/out"
sha256sum "$binary" "$input" "$restart" "$audit/wor119_candidate_source.tar.gz" > "$run/inputs.sha256"
cd "$run"
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$binary" -r "$restart" -i "$input" -d "$run/out" time/tlim=0.1 \
  > "$run/run.log" 2>&1
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/wor119_fld_xd_baseline.prim_x_slice.00020.athdf"
printf 'validated=yes\n' > "$run/result.txt"
