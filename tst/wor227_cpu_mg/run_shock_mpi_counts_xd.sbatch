#!/bin/bash
# Diagnostic-only PMPI counts for short Mach 2/5 NR-FLD runs; not a timer.
# Required: WOR227_BASE_ROOT, WOR227_SHOCK_ROOT, WOR227_BASE_BUILD,
# WOR227_TRIAL_BUILD, WOR227_MACH=2|5.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --job-name=wor227_shock_mpi
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
shock_root=${WOR227_SHOCK_ROOT:?}
base_build=${WOR227_BASE_BUILD:?}
trial_build=${WOR227_TRIAL_BUILD:?}
mach=${WOR227_MACH:?}
[[ $mach == 2 || $mach == 5 ]]
job=$shock_root/diagnostics/mach${mach}_${SLURM_JOB_ID}
mkdir -p "$job/runs"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
printf 'mach=%s\nbase_build=%s\ntrial_build=%s\njob_id=%s\n' \
  "$mach" "$base_build" "$trial_build" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$shock_root/scripts/run_shock_mpi_counts_xd.sbatch" > "$job/runner.sha256"

base_bin=$shock_root/builds/base_${base_build}/build/bin/athena
trial_bin=$shock_root/builds/trial_${trial_build}/build/bin/athena
input=$base_root/source/inputs/radiation/athinput.nrfld_radiative_shock_mach${mach}
profiler=$base_root/runs/mpi_counts_360005/libwor227_mpi_counts.so
test -x "$base_bin" && test -x "$trial_bin" && test -f "$input" && test -f "$profiler"
sha256sum "$base_bin" "$trial_bin" "$input" "$profiler" > "$job/sources.sha256"
args=(time/nlim=4 time/tlim=1e60
  output2/dt=1e60 output3/dt=1e60 output4/dt=1e60)
printf '%q ' "${args[@]}" > "$job/runtime.args"

for variant in base trial; do
  run_dir=$job/runs/$variant
  mkdir -p "$run_dir"
  cp "$input" "$run_dir/input.template"
  if [[ $variant == base ]]; then binary=$base_bin; else binary=$trial_bin; fi
  cd "$run_dir"
  LD_PRELOAD=$profiler srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 \
    --ntasks-per-node=8 "$binary" -i input.template "${args[@]}" \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(grep -c 'WOR227_MPI_COUNTS rank=' stderr.log)" -eq 8
done
printf 'PASS\n' > "$job/complete"
