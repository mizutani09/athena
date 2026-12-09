#!/bin/bash
# Build the same radiative-shock configuration from one immutable source copy.
# Required: WOR227_SOURCE_ROOT, WOR227_SHOCK_ROOT, WOR227_VARIANT=base|trial,
# WOR227_SOURCE_COMMIT, WOR227_SRC_TREE.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_shock_build
set -euo pipefail

source_root=${WOR227_SOURCE_ROOT:?}
shock_root=${WOR227_SHOCK_ROOT:?}
variant=${WOR227_VARIANT:?}
source_commit=${WOR227_SOURCE_COMMIT:?}
src_tree=${WOR227_SRC_TREE:?}
[[ $variant == base || $variant == trial ]]
job=$shock_root/builds/${variant}_${SLURM_JOB_ID}
mkdir -p "$job/build"
cp -a "$source_root/source/." "$job/build/"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
module list > "$job/modules.txt" 2>&1
printf 'variant=%s\nsource_commit=%s\nsrc_tree=%s\njob_id=%s\n' \
  "$variant" "$source_commit" "$src_tree" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$shock_root/scripts/build_shock_xd.sbatch" > "$job/runner.sha256"
configure=(--prob=nrfld_radiative_shock --coord=cartesian --eos=adiabatic
  -nrmgfld -hdf5 -mpi --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
printf '%q ' "${configure[@]}" > "$job/configure.args"
cd "$job/build"
python3 configure.py "${configure[@]}" > "$job/configure.log" 2>&1
make -j8 > "$job/build.log" 2>&1
sha256sum bin/athena > "$job/binary.sha256"
printf 'PASS\n' > "$job/complete"
