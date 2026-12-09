#!/bin/bash
# Build pinned NR-FLD 3D coupled HD benchmark on a short Slurm allocation.
# Required: WOR227_BASE_ROOT, WOR227_3D_ROOT, WOR227_SOURCE_COMMIT,
# WOR227_SRC_TREE, WOR227_RUNNER_COMMIT.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_3d_build
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
root=${WOR227_3D_ROOT:?}
job=$root/builds/$SLURM_JOB_ID
mkdir -p "$job/source"
cp -a "$base_root/source/." "$job/source/"
overlay=${WOR227_SMOOTHER_OVERLAY:?}
test -f "$overlay"
cp "$overlay" "$job/source/src/linear_solver/linearMG/linearMG.cpp"
sha256sum "$overlay" "$job/source/src/linear_solver/linearMG/linearMG.cpp" > "$job/overlay.sha256"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
module list > "$job/modules.txt" 2>&1
printf 'source_commit=%s\nsrc_tree=%s\nrunner_commit=%s\njob_id=%s\n' \
  "${WOR227_SOURCE_COMMIT:?}" "${WOR227_SRC_TREE:?}" \
  "${WOR227_RUNNER_COMMIT:?}" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$root/scripts/build_smoother7_xd.sbatch" > "$job/runner.sha256"

configure=(--prob=nrfld_lis_performance_ideal --coord=cartesian --eos=adiabatic
  -nrmgfld -hdf5 -mpi --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
printf '%q ' "${configure[@]}" > "$job/configure.args"
cd "$job/source"
python3 configure.py "${configure[@]}" > "$job/configure.log" 2>&1
make -j8 > "$job/build.log" 2>&1
sha256sum bin/athena > "$job/binary.sha256"
printf 'PASS\n' > "$job/complete"
