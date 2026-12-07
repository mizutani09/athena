#!/usr/bin/env bash
# Isolated XD build for the coupled 3D AMR zero-local-block rank gate.
#SBATCH --job-name=wor199_amr_build
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor199-followup-20261204/build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
for var in CPATH LIBRARY_PATH LD_LIBRARY_PATH; do
  IFS=: read -r -a entries <<< "${!var:-}"
  filtered=()
  for entry in "${entries[@]}"; do
    case "$entry" in /work/opt/local/miniconda3/py312_24.9.2/*) ;; *) filtered+=("$entry") ;; esac
  done
  export "$var=$(IFS=:; printf '%s' "${filtered[*]}")"
done
root=/work/mizutaniks/wor199-followup-20261204
source_dir="$root/source"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
cd "$source_dir"
python3 configure.py --prob=nrfld_diff_amr_interface --eos=adiabatic \
  -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx \
  '--cflag=-O3 -DMPICH_SKIP_MPICXX' > "$root/configure-amr.log" 2>&1
make clean > "$root/clean-amr.log" 2>&1
make -j8 > "$root/make-amr.log" 2>&1
cp bin/athena "$root/amr-athena"
sha256sum "$root/amr-athena" "$source_dir/src/linear_solver/schur_correction_smoother.cpp" \
  > "$root/amr-build.sha256"
printf 'COMPLETED AMR build source=%s binary=%s\n' \
  "$WOR199_SOURCE_SHA" "$(sha256sum "$root/amr-athena")"
