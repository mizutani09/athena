#!/usr/bin/env bash
# Controlled 3D shock-tube run with cubic 8x8x8 blocks, at the archive's dx.
# Submit with --export=ALL,AUDIT_SOURCE=candidate,AUDIT_CASE=baseline,AUDIT_TLIM=0.005.
# Source is either candidate or old; case is baseline or no_riemann_pressure.
# The x grid, x solver, CFL, source units, and output times match the archive.
# The Newton/MG code requires logically cubic MeshBlocks.
#SBATCH --job-name=fld_shock_thin
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/wor119_thin_%j.out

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

: "${AUDIT_SOURCE:?set candidate or old}"
: "${AUDIT_CASE:?set baseline or no_riemann_pressure}"
: "${AUDIT_TLIM:?set 0.005 or 0.1}"
AUDIT_LAYOUT=${AUDIT_LAYOUT:-thin8}
audit=/work/mizutaniks/wor91/fld_error_audit_20261204
case "$AUDIT_SOURCE" in
  candidate) binary="$audit/wor119_candidate_src/bin/athena"; source_tar="$audit/wor119_candidate_source.tar.gz" ;;
  old) binary="$audit/wor119_fld_src/bin/athena"; source_tar="$audit/wor119_fld_source.tar.gz" ;;
  *) exit 2 ;;
esac
input="$audit/wor119_fld_${AUDIT_LAYOUT}_${AUDIT_CASE}.input"
run="$audit/wor119_${AUDIT_LAYOUT}_${AUDIT_SOURCE}_${AUDIT_CASE}_${SLURM_JOB_ID}"
mkdir -p "$run/out"
sha256sum "$binary" "$input" "$source_tar" > "$run/inputs.sha256"
input_args=(-i "$input")
if [[ -n ${AUDIT_RESTART:-} ]]; then
  test -f "$AUDIT_RESTART"
  sha256sum "$AUDIT_RESTART" >> "$run/inputs.sha256"
  input_args=(-r "$AUDIT_RESTART" -i "$input")
fi
cd "$run"
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$binary" "${input_args[@]}" -d "$run/out" "time/tlim=$AUDIT_TLIM" > "$run/run.log" 2>&1
grep -q '^Terminating on time limit' "$run/run.log"
printf 'source=%s\nlayout=%s\ncase=%s\ntlim=%s\nrestart=%s\nvalidated=yes\n' \
  "$AUDIT_SOURCE" "$AUDIT_LAYOUT" "$AUDIT_CASE" "$AUDIT_TLIM" "${AUDIT_RESTART:-none}" > "$run/result.txt"
