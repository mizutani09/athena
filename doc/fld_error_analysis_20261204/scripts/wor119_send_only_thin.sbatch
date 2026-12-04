#!/usr/bin/env bash
# Isolate the only the old SEND_FLDADV dependency on the frozen-source thin layout.
#SBATCH --job-name=fld_shock_send
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/wor119_send_only_%j.out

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
build="$audit/wor119_old_send_only_src"
run="$audit/wor119_send_only_thin_${SLURM_JOB_ID}"
mkdir -p "$build" "$run/out"
tar -xzf "$audit/wor119_candidate_source.tar.gz" -C "$build"
cd "$build"
patch -p1 < "$audit/wor119_old_send_only.patch" > "$run/patch.log"
python3 configure.py --prob=nrfld_shock_tube --eos=adiabatic -nrmgfld -mpi -hdf5 \
  > "$run/configure.log" 2>&1
make -j12 > "$run/build.log" 2>&1
binary="$build/bin/athena"
input="$audit/wor119_fld_thin8_baseline.input"
sha256sum "$binary" "$input" "$audit/wor119_candidate_source.tar.gz" \
  "$audit/wor119_old_send_only.patch" > "$run/inputs.sha256"
cd "$run"
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$binary" -i "$input" -d "$run/out" time/tlim=0.05 > "$run/run.log" 2>&1
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/wor119_fld_thin8_baseline.prim_x_slice.00010.athdf"
printf 'validated=yes\n' > "$run/result.txt"
