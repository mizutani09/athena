#!/usr/bin/env bash
#SBATCH --job-name=w216_fast_build
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_default_jv_20261216/fast3_build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
root=/work/mizutaniks/wor216_default_jv_20261216
cd "$root/fast3_source"
sha256sum src/bvals/cc/bvals_cc.cpp src/newton_raphson/Newton_Raphson.cpp src/nr_multigrid/NRFLD.cpp src/utils/nrfld_face_reconstruction.hpp > "$root/fast3_source.sha256"
make -j16
sha256sum bin/athena > "$root/fast3_binary.sha256"
