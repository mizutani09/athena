#!/usr/bin/env bash
#SBATCH --job-name=wor199_cuboid_build
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor199-lis-20261130/logs/%x_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
for var in CPATH LIBRARY_PATH LD_LIBRARY_PATH; do
  IFS=: read -r -a entries <<< "${!var:-}"
  filtered=()
  for entry in "${entries[@]}"; do
    case "$entry" in /work/opt/local/miniconda3/py312_24.9.2/*) ;; *) filtered+=("$entry") ;; esac
  done
  export "$var=$(IFS=:; printf '%s' "${filtered[*]}")"
done
root=/work/mizutaniks/wor199-lis-20261130
cd "$root"
printf 'c53d862922d65eb0f3edeffe0d000faeafe4ae034dce9288396567cbe698e4ab  incoming/nrfld_diff_amr_interface-cuboid.cpp\n6420924ba9349281dad6c996c52ebb409037879ecb21c2d01f5a1435f8b088b7  incoming/wor199-adaptive-3d-cuboid-v2-input\n' | sha256sum -c -
cp incoming/nrfld_diff_amr_interface-cuboid.cpp source/src/pgen/nrfld_diff_amr_interface.cpp
cd source
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx > "$root/logs/cuboid-native-configure.log" 2>&1
make clean > "$root/logs/cuboid-native-clean.log" 2>&1
make -j8 > "$root/logs/cuboid-native-make.log" 2>&1
cp bin/athena "$root/native-cuboid-athena"
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx --include="$root/lis-install/include" --lib_path="$root/lis-install/lib" --lib=lis '--cflag=-DNRFLD_LIS_MPI -DMPICH_SKIP_MPICXX' > "$root/logs/cuboid-lis-configure.log" 2>&1
make clean > "$root/logs/cuboid-lis-clean.log" 2>&1
make -j8 > "$root/logs/cuboid-lis-make.log" 2>&1
cp bin/athena "$root/lis-cuboid-athena"
sha256sum "$root/native-cuboid-athena" "$root/lis-cuboid-athena"
printf 'COMPLETED cuboid build\n'
