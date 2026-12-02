#!/usr/bin/env bash
# Isolated Lis-enabled sample build. Native and Lis paths share this binary.
#SBATCH --job-name=wor199_scale_build
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor199-lis-scale-20261202/build_%j.log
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
root=/work/mizutaniks/wor199-lis-scale-20261202
source_dir="$root/source"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
cd "$source_dir"
python3 configure.py --prob=nrfld_lis_performance_ideal --eos=adiabatic \
  -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx \
  --include=/work/mizutaniks/wor199-lis-20261130/lis-install/include \
  --lib_path=/work/mizutaniks/wor199-lis-20261130/lis-install/lib \
  --lib=lis '--cflag=-O3 -DNRFLD_LIS_MPI -DMPICH_SKIP_MPICXX' \
  > "$root/configure-sample.log" 2>&1
make clean > "$root/clean-sample.log" 2>&1
make -j8 > "$root/make-sample.log" 2>&1
cp bin/athena "$root/sample-athena"
sha256sum "$root/sample-athena" "$source_dir/src/pgen/nrfld_lis_performance_ideal.cpp" \
  "$source_dir/inputs/radiation/athinput.nrfld_lis_performance_ideal_64" \
  > "$root/sample-build.sha256"
printf 'COMPLETED sample build %s\n' "$WOR199_SOURCE_SHA"
