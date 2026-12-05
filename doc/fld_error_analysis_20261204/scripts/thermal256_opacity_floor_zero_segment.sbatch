#!/usr/bin/env bash
# Restarted N256 zero-Rosseland-floor control; each half fits M-test-a walltime.
#SBATCH --job-name=fld_thermal256_chi0_seg
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/thermal256_chi0_seg_%j.out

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

: "${AUDIT_STAGE:?set stage}"
: "${AUDIT_TLIM:?set time limit}"
audit=/work/mizutaniks/wor91/fld_error_audit_20261204
binary="$audit/thermal128_average_src/bin/athena"
input="$audit/thermal256_opacity_floor_zero_segment.input"
run="$audit/thermal256_chi0_segment${AUDIT_STAGE}_${SLURM_JOB_ID}"
mkdir -p "$run/out"
sha256sum "$binary" "$input" "$audit/thermal128_ghost_source.tar.gz" \
  "$audit/thermal_cell_average_init_diagnostic.patch" > "$run/inputs.sha256"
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
test -f "$run/out/thermal256_opacity_floor_zero.final.rst"
if [[ "$AUDIT_STAGE" == 2 ]]; then
  test -f "$run/out/thermal256_opacity_floor_zero.full3d.00001.athdf"
fi
printf 'stage=%s\ntlim=%s\nrestart=%s\nvalidated=yes\n' \
  "$AUDIT_STAGE" "$AUDIT_TLIM" "${AUDIT_RESTART:-none}" > "$run/result.txt"
