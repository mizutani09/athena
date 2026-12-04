#!/usr/bin/env bash
# Build the opt-in FV-initialization diagnostic from the ghost-corrected source
# and run its N128 cell-average branch with 12 ranks on XD.
#SBATCH --job-name=fld_thermal128_avg
#SBATCH --account=a
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/thermal128_average_%j.out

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
build="$audit/thermal128_average_src"
run="$audit/thermal128_average_${SLURM_JOB_ID}"
mkdir -p "$build" "$run/out"
tar -xzf "$audit/thermal128_ghost_source.tar.gz" -C "$build"
cp "$audit/wor119_candidate_src/Makefile.in" "$build/Makefile.in"
cd "$build"
patch -p1 < "$audit/thermal_cell_average_init_diagnostic.patch" > "$run/patch.log"
python3 configure.py --prob=nrfld_thermal_wave --eos=general/thermal_wave \
  -nrmgfld -hdf5 -mpi > "$run/configure.log" 2>&1
make -j12 > "$run/build.log" 2>&1
sha256sum bin/athena src/pgen/nrfld_thermal_wave.cpp "$audit/thermal128_ghost_source.tar.gz" \
  "$audit/thermal_cell_average_init_diagnostic.patch" "$audit/thermal128_cell_average.input" \
  > "$run/inputs.sha256"
cd "$run"
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$build/bin/athena" -i "$audit/thermal128_cell_average.input" -d "$run/out" \
  > "$run/run.log" 2>&1
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/thermal128_initial_cell_average.full3d.00001.athdf"
printf 'validated=yes\n' > "$run/result.txt"
