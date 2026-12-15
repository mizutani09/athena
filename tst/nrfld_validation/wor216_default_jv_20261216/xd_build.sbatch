#!/usr/bin/env bash
# Build fixed-source control and directional-Jv-only candidate on XD2000.
#SBATCH --job-name=w216_default_jv_build
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_default_jv_20261216/build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
root=/work/mizutaniks/wor216_default_jv_20261216
for mode in base jv; do
  cd "$root/${mode}_source"
  sha256sum Makefile src/defs.hpp src/pgen/nrfld_diff_amr_interface.cpp \
    src/utils/nrfld_face_reconstruction.hpp src/bvals/bvals_refine.cpp \
    src/bvals/cc/bvals_cc.cpp > "$root/${mode}_source.sha256"
  make -j16
  sha256sum bin/athena > "$root/${mode}_binary.sha256"
done
