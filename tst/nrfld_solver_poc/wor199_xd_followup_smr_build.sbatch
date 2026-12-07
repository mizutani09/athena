#!/usr/bin/env bash
# Independent current-source RSG static-mesh-refinement build.
#SBATCH --job-name=wor199_smr_build
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor199-followup-20261204/smr_build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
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
source_dir="$root/source-smr"
lis=/work/mizutaniks/wor199-lis-20261130/lis-install
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
test -r "$lis/include/lis.h" && test -r "$lis/lib/liblis.a"
cd "$source_dir"
python3 configure.py --prob=nrfld_conv_star --eos=adiabatic -nrmgfld \
  -hdf5 -h5double -mpi --ccmd=mpicxx \
  --include="$lis/include" --lib_path="$lis/lib" --lib=lis \
  '--cflag=-O3 -DNRFLD_LIS_MPI -DMPICH_SKIP_MPICXX' \
  > "$root/configure-smr.log" 2>&1
make clean > "$root/clean-smr.log" 2>&1
make -j8 > "$root/make-smr.log" 2>&1
cp bin/athena "$root/smr-athena"
sha256sum "$root/smr-athena" > "$root/smr-build.sha256"
printf 'source=%s\nbinary=%s\n' "$WOR199_SOURCE_SHA" \
  "$(sha256sum "$root/smr-athena")" > "$root/smr-build-manifest.txt"
