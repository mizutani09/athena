#!/usr/bin/env bash
# Archived N1024 FLD source plus only the frozen face-state reconstruction patch.
#SBATCH --job-name=fld_facefix_pilot
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/wor119_facefix_pilot_%j.out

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
binary="$audit/wor119_facefix_src/bin/athena"
for case in baseline; do
  input="$audit/wor119_fld_${case}.input"
  run="$audit/wor119_facefix_pilot_${SLURM_JOB_ID}"
  mkdir -p "$run/out"
  sha256sum "$binary" "$input" "$audit/wor119_fld_source.tar.gz" "$audit/wor119_face_state_patch.patch" > "$run/inputs.sha256"
  cd "$run"
  set +e
  srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
    "$binary" -i "$input" -d "$run/out" time/tlim=0.005 > "$run/run.log" 2>&1
  raw=$?
  set -e
  printf 'case=%s\nraw_srun_exit=%s\n' "$case" "$raw" > "$run/result.txt"
  test "$raw" -eq 0
  grep -q '^Terminating on time limit' "$run/run.log"
  if [[ $case == baseline ]]; then id=wor119_fld_xd_baseline
  else id=wor119_fld_xd_no_riemann_pressure; fi
  test -f "$run/out/${id}.prim_x_slice.00001.athdf"
  printf 'validated=yes\n' >> "$run/result.txt"
done
