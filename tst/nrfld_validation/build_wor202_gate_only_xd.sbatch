#!/bin/bash
# Build the gate-only WOR-202 comparison variant from the copied collapse tree.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor202_gatebuild
#SBATCH --output=/work/mizutaniks/wor202/adaptive_ab_20261204/wor202_gatebuild_%j.log
set -euo pipefail

root=/work/mizutaniks/wor202/adaptive_ab_20261204
source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
cd "$root/adaptive_gateonly_collapse"
if grep -q -- '-qopenmp-simd' Makefile; then
  echo 'Unexpected SIMD flag in copied collapse Makefile' >&2
  exit 1
fi
# NRFLD.hpp changed its object layout; Athena++'s Makefile does not track
# header dependencies, so rebuild every object in this independent copy.
find obj bin -type f -delete
make -j8
cp bin/athena "$root/stage/athena_gateonly_collapse"
sha256sum "$root/stage/athena_gateonly_collapse"
