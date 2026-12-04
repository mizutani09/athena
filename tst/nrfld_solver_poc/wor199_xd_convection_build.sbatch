#!/usr/bin/env bash
# Build current Lis/native table-EOS convection executable in an isolated worktree.
#SBATCH --job-name=wor199_conv_build
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor199-lis-scale-20261202/convection_build_%j.log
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
source_dir="$root/source-convection"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
cd "$source_dir"
python3 configure.py --prob=simple_convection_lhllc_fld \
  --eos=general/eos_table --flux=lhllc -nrmgfld -hdf5 -h5double \
  -mpi --ccmd=mpicxx \
  --include=/work/mizutaniks/wor199-lis-20261130/lis-install/include \
  --lib_path=/work/mizutaniks/wor199-lis-20261130/lis-install/lib \
  --lib=lis '--cflag=-O3 -DNRFLD_LIS_MPI -DMPICH_SKIP_MPICXX' \
  > "$root/configure-convection.log" 2>&1
make clean > "$root/clean-convection.log" 2>&1
make -j8 > "$root/make-convection.log" 2>&1
cp bin/athena "$root/convection-athena"
sha256sum "$root/convection-athena" > "$root/convection-build.sha256"
printf 'COMPLETED convection build %s\n' "$WOR199_SOURCE_SHA"
