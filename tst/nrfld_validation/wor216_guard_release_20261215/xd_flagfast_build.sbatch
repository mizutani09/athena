#!/usr/bin/env bash
#SBATCH --job-name=w216_flagfast_build
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_jv_derivative_20261215/flagfast_build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
root=/work/mizutaniks/wor216_guard_jv_derivative_20261215
cd "$root/source_flagfast"
sha256sum src/utils/nrfld_face_reconstruction.hpp > "$root/flagfast_source.sha256"
make clean
make -j16
sha256sum bin/athena > "$root/flagfast_binary.sha256"
