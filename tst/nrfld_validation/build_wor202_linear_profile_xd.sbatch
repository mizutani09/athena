#!/bin/bash
# Identical temporary linear-solve timing patch on separate baseline/adaptive copies.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor202_linprofile_build
#SBATCH --output=/work/mizutaniks/wor202/adaptive_ab_20261204/wor202_linprofile_build_%j.log
set -euo pipefail

root=/work/mizutaniks/wor202/adaptive_ab_20261204
source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
mkdir -p "$root/stage/linear_profile_binaries_v5"
for arm in base adaptive; do
  if [[ $arm == base ]]; then source_dir=$root/base_collapse; else source_dir=$root/adaptive_gateonly_collapse; fi
  destination=$root/profile_${arm}_collapse_20261204_v5
  if test -e "$destination"; then echo "Existing profile source: $destination" >&2; exit 1; fi
  cp -a "$source_dir" "$destination"
  cd "$destination"
  test -f Makefile
  if grep -q -- '-qopenmp-simd' Makefile; then echo 'Unexpected SIMD flag' >&2; exit 1; fi
  python3 "$root/stage/profile_wor202_linear_solve.py" "$destination"
  sha256sum src/linear_solver/linearMG/linearMG.cpp > "$root/stage/linear_profile_binaries_v5/source_${arm}.sha256"
  find obj bin -type f -delete
  make -j8 > "$root/stage/linear_profile_binaries_v5/build_${arm}.log" 2>&1
  cp bin/athena "$root/stage/linear_profile_binaries_v5/athena_${arm}"
  sha256sum "$root/stage/linear_profile_binaries_v5/athena_${arm}"
done
