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
variant=${WOR199_VARIANT:-hd}
case "$variant" in
  hd) source_dir="$root/source"; binary="$root/sample-athena";
      log_suffix=sample; build_flags=();;
  mhd) source_dir="$root/source-mhd"; binary="$root/sample-mhd-athena";
       log_suffix=sample-mhd; build_flags=(-b --flux=hlld);;
  *) echo "Unknown variant: $variant" >&2; exit 2;;
esac
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
cd "$source_dir"
python3 configure.py --prob=nrfld_lis_performance_ideal --eos=adiabatic \
  -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx "${build_flags[@]}" \
  --include=/work/mizutaniks/wor199-lis-20261130/lis-install/include \
  --lib_path=/work/mizutaniks/wor199-lis-20261130/lis-install/lib \
  --lib=lis '--cflag=-O3 -DNRFLD_LIS_MPI -DMPICH_SKIP_MPICXX' \
  > "$root/configure-${log_suffix}.log" 2>&1
make clean > "$root/clean-${log_suffix}.log" 2>&1
make -j8 > "$root/make-${log_suffix}.log" 2>&1
cp bin/athena "$binary"
sha256sum "$binary" "$source_dir/src/pgen/nrfld_lis_performance_ideal.cpp" \
  "$source_dir/inputs/radiation/athinput.nrfld_lis_performance_ideal_64" \
  > "$root/${log_suffix}-build.sha256"
printf 'COMPLETED %s build %s\n' "$variant" "$WOR199_SOURCE_SHA"
