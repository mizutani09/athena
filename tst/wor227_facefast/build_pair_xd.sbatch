#!/bin/bash
# Build baseline and one-file face-fast trial from the fixed source snapshot.
# Required: WOR227_BASE_ROOT, WOR227_FACE_ROOT, WOR227_FACE_OVERLAY.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_face_build
set -euo pipefail
base=${WOR227_BASE_ROOT:?}
root=${WOR227_FACE_ROOT:?}
overlay=${WOR227_FACE_OVERLAY:?}
job=$root/builds/$SLURM_JOB_ID
mkdir -p "$job"
source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
module list > "$job/modules.txt" 2>&1
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
sha256sum "$root/scripts/build_pair_xd.sbatch" "$overlay" > "$job/source_overlays.sha256"
printf 'fixed_commit=%s\ntrial_commit=%s\ntrial_src_tree=%s\n' \
  "${WOR227_FIXED_COMMIT:?}" "${WOR227_TRIAL_COMMIT:?}" \
  "${WOR227_TRIAL_SRC_TREE:?}" > "$job/manifest.txt"
for variant in baseline trial; do
  mkdir -p "$job/$variant/source"
  cp -a "$base/source/." "$job/$variant/source/"
  if [[ $variant == trial ]]; then
    cp "$overlay" "$job/$variant/source/src/linear_solver/schur_athena_system.cpp"
  fi
  cd "$job/$variant/source"
  sha256sum src/linear_solver/schur_athena_system.cpp > "$job/${variant}_source_file.sha256"
  python3 configure.py --prob=nrfld_diff_amr_interface --coord=cartesian \
    --eos=adiabatic -nrmgfld -mpi -hdf5 -h5double \
    --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3 \
    > "$job/${variant}_configure.log" 2>&1
  make -j16 > "$job/${variant}_build.log" 2>&1
  sha256sum bin/athena > "$job/${variant}_binary.sha256"
done
printf 'PASS\n' > "$job/complete"
