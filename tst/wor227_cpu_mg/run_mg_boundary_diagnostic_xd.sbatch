#!/bin/bash
# WOR-227 diagnostic only: isolate MG boundary calls during Mach 2/5 FLD runs.
# Stage the one-file diagnostic overlay at $WOR227_DIAG_ROOT/overlay/bvals_mg.cpp.
# Required: WOR227_BASE_ROOT, WOR227_DIAG_ROOT, WOR227_SOURCE_COMMIT,
# WOR227_SRC_TREE, WOR227_RUNNER_COMMIT.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_mg_boundary
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
diag_root=${WOR227_DIAG_ROOT:?}
source_commit=${WOR227_SOURCE_COMMIT:?}
src_tree=${WOR227_SRC_TREE:?}
runner_commit=${WOR227_RUNNER_COMMIT:?}
job=$diag_root/jobs/$SLURM_JOB_ID
mkdir -p "$job/source" "$job/runs"
cp -a "$base_root/source/." "$job/source/"
cp "$diag_root/overlay/bvals_mg.cpp" "$job/source/src/bvals/cc/mg/bvals_mg.cpp"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
printf 'source_commit=%s\nsrc_tree=%s\nrunner_commit=%s\njob_id=%s\n' \
  "$source_commit" "$src_tree" "$runner_commit" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$diag_root/scripts/run_mg_boundary_diagnostic_xd.sbatch" \
  "$diag_root/overlay/bvals_mg.cpp" > "$job/staged.sha256"

configure=(--prob=nrfld_radiative_shock --coord=cartesian --eos=adiabatic
  -nrmgfld -hdf5 -mpi --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
printf '%q ' "${configure[@]}" > "$job/configure.args"
cd "$job/source"
python3 configure.py "${configure[@]}" > "$job/configure.log" 2>&1
make -j8 > "$job/build.log" 2>&1
sha256sum bin/athena > "$job/binary.sha256"

profiler=$base_root/runs/mpi_counts_360005/libwor227_mpi_counts.so
test -f "$profiler"
sha256sum "$profiler" > "$job/profiler.sha256"
args=(time/nlim=4 time/tlim=1e60
  output2/dt=1e60 output3/dt=1e60 output4/dt=1e60)
printf '%q ' "${args[@]}" > "$job/runtime.args"
for mach in 2 5; do
  run_dir=$job/runs/mach$mach
  mkdir -p "$run_dir"
  input=$base_root/source/inputs/radiation/athinput.nrfld_radiative_shock_mach$mach
  cp "$input" "$run_dir/input.template"
  sha256sum "$input" > "$run_dir/input.sha256"
  cd "$run_dir"
  LD_PRELOAD=$profiler srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 \
    --ntasks-per-node=8 "$job/source/bin/athena" -i input.template "${args[@]}" \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(grep -c 'WOR227_MPI_COUNTS rank=' stderr.log)" -eq 8
  test "$(grep -c 'WOR227_MG_BOUNDARY rank=' stderr.log)" -ge 8
done
printf 'PASS\n' > "$job/complete"
