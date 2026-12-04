#!/usr/bin/env bash
# Exact-layout frozen-source N1024 shock continuation on the 30-minute test queue.
# Set AUDIT_SEGMENT, AUDIT_TLIM and, after segment 1, AUDIT_RESTART.
#SBATCH --job-name=fld_shock_exact
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/wor119_exact_%j.out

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

: "${AUDIT_SEGMENT:?set segment number}"
: "${AUDIT_TLIM:?set absolute final time}"
audit=/work/mizutaniks/wor91/fld_error_audit_20261204
binary="$audit/wor119_candidate_src/bin/athena"
input="$audit/wor119_fld_baseline_checkpoint.input"
run="$audit/wor119_candidate_exact_segment${AUDIT_SEGMENT}_${SLURM_JOB_ID}"
mkdir -p "$run/out"
sha256sum "$binary" "$input" "$audit/wor119_candidate_source.tar.gz" > "$run/inputs.sha256"
input_args=(-i "$input")
if [[ -n ${AUDIT_RESTART:-} ]]; then
  test -f "$AUDIT_RESTART"
  sha256sum "$AUDIT_RESTART" >> "$run/inputs.sha256"
  input_args=(-r "$AUDIT_RESTART" -i "$input")
fi
cd "$run"
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$binary" "${input_args[@]}" -d "$run/out" "time/tlim=$AUDIT_TLIM" \
  > "$run/run.log" 2>&1
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/wor119_fld_xd_baseline.final.rst"
printf 'segment=%s\ntlim=%s\nrestart=%s\nvalidated=yes\n' \
  "$AUDIT_SEGMENT" "$AUDIT_TLIM" "${AUDIT_RESTART:-none}" > "$run/result.txt"
