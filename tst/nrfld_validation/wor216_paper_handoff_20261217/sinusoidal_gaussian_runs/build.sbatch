#!/usr/bin/env bash
#SBATCH --job-name=w216_sin_build
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_sinusoidal_pulse_20261217/build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
cd /work/mizutaniks/wor216_sinusoidal_pulse_20261217/source
make -j8
sha256sum src/pgen/nrfld_diff_amr_interface.cpp src/nr_multigrid/NRFLD.cpp bin/athena
