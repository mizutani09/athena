#!/usr/bin/env bash
#SBATCH --job-name=w216_release_build
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_integration_20261215/release_build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
root=/work/mizutaniks/wor216_guard_integration_20261215
cd "$root/release_source"
sha256sum src/bvals/bvals_refine.cpp src/linear_solver/schur_athena_system.cpp \
  src/nr_multigrid/NRFLD.cpp src/nr_multigrid/NRFLD.hpp \
  src/nr_multigrid/NRFLD_jacobian_diagnostic.cpp \
  src/pgen/nrfld_diff_amr_interface.cpp src/utils/nrfld_face_reconstruction.hpp \
  > "$root/release_source_files.sha256"
make clean
make -j16
sha256sum bin/athena > "$root/release_binary.sha256"
