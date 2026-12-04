#!/usr/bin/env bash
# Independent current-source Lis/native production problem builds.
#SBATCH --job-name=wor199_opt_build
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor199-followup-20261204/optional_build_%j.log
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
lis=/work/mizutaniks/wor199-lis-20261130/lis-install
test -r "$lis/include/lis.h" && test -r "$lis/lib/liblis.a"
for variant in hd mhd collapse; do
  source_dir="$root/source-$variant"
  test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
  cd "$source_dir"
  flags=(--prob=nrfld_lis_performance_ideal --eos=adiabatic)
  if [[ "$variant" == mhd ]]; then flags+=(-b --flux=hlld); fi
  if [[ "$variant" == collapse ]]; then
    flags=(--prob=protostellar_core_fld --eos=general/eos_table
      -b --grav=mg --nscalars=1)
  fi
  python3 configure.py "${flags[@]}" -nrmgfld -hdf5 -h5double -mpi \
    --ccmd=mpicxx --include="$lis/include" --lib_path="$lis/lib" --lib=lis \
    '--cflag=-O3 -DNRFLD_LIS_MPI -DMPICH_SKIP_MPICXX' \
    > "$root/configure-$variant.log" 2>&1
  make clean > "$root/clean-$variant.log" 2>&1
  make -j8 > "$root/make-$variant.log" 2>&1
  cp bin/athena "$root/$variant-athena"
  sha256sum "$root/$variant-athena" > "$root/$variant-build.sha256"
  printf 'COMPLETED %s source=%s binary=%s\n' "$variant" "$WOR199_SOURCE_SHA" \
    "$(sha256sum "$root/$variant-athena")"
done
