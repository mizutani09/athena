#!/usr/bin/env bash
# Fixed-publication versus guarded candidate, archived collapse build options.
#SBATCH --job-name=w216_collapse_build
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_collapse_gate_20261215/build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
root=/work/mizutaniks/wor216_guard_collapse_gate_20261215
for mode in fixed candidate; do
  cd "$root/${mode}_source"
  sha256sum Makefile src/defs.hpp src/pgen/protostellar_core_fld.cpp \
    src/utils/nrfld_face_reconstruction.hpp src/nr_multigrid/NRFLD.cpp \
    > "$root/${mode}_source.sha256"
  make clean
  make -j16
  sha256sum bin/athena > "$root/${mode}_binary.sha256"
done
