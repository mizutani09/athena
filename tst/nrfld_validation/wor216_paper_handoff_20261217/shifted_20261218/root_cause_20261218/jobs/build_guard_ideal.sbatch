#!/usr/bin/env bash
#SBATCH --job-name=w216_guard_ideal
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/build_guard_ideal_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
cd /work/mizutaniks/wor216_shifted_root_cause_20261218/guard/source
make -j8
sha256sum src/pgen/nrfld_diff_amr_interface.cpp src/nr_multigrid/NRFLD.cpp bin/athena
