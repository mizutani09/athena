#!/usr/bin/env bash
# Continue a frozen-source task-dependency shock control from t=0.05 to 0.1.
# Export AUDIT_MODE=schedule_all or send_only and AUDIT_RESTART=...final.rst.
#SBATCH --job-name=fld_shock_sched2
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/wor119_schedule_continue_%j.out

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

: "${AUDIT_MODE:?set schedule_all or send_only}"
: "${AUDIT_RESTART:?set the completed t=0.05 checkpoint}"
audit=/work/mizutaniks/wor91/fld_error_audit_20261204
case "$AUDIT_MODE" in
  schedule_all) binary="$audit/wor119_old_schedule_src/bin/athena"; patch="$audit/old_schedule_ab.patch" ;;
  send_only) binary="$audit/wor119_old_send_only_src/bin/athena"; patch="$audit/wor119_old_send_only.patch" ;;
  *) exit 2 ;;
esac
input="$audit/wor119_fld_thin8_baseline.input"
run="$audit/wor119_${AUDIT_MODE}_continue_${SLURM_JOB_ID}"
test -f "$AUDIT_RESTART"
mkdir -p "$run/out"
sha256sum "$binary" "$input" "$AUDIT_RESTART" \
  "$audit/wor119_candidate_source.tar.gz" "$patch" > "$run/inputs.sha256"
cd "$run"
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$binary" -r "$AUDIT_RESTART" -i "$input" -d "$run/out" time/tlim=0.1 \
  > "$run/run.log" 2>&1
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/wor119_fld_thin8_baseline.prim_x_slice.00020.athdf"
printf 'mode=%s\nvalidated=yes\n' "$AUDIT_MODE" > "$run/result.txt"
