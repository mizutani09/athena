#!/usr/bin/env bash
# Incremental rebuild after isolating the fine-ghost directional correction.
#SBATCH --job-name=w216_default_jv_rebuild
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_default_jv_20261216/rebuild_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
root=/work/mizutaniks/wor216_default_jv_20261216
cd "$root/jv_source"
make -j16
sha256sum bin/athena > "$root/jv_binary.sha256"
sha256sum src/utils/nrfld_face_reconstruction.hpp src/bvals/bvals_refine.cpp \
  src/bvals/cc/bvals_cc.cpp src/nr_multigrid/NRFLD.cpp \
  src/nr_multigrid/NRFLD_jacobian_diagnostic.cpp \
  src/linear_solver/schur_athena_system.cpp > "$root/jv_source.sha256"
