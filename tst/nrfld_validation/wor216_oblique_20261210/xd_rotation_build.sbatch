#!/usr/bin/env bash
#SBATCH --job-name=wor216_rotation_build
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_rotation_20261210/logs/build_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export OMP_NUM_THREADS=1
cd /work/mizutaniks/wor216_rotation_20261210/source
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx
make -j16 > /work/mizutaniks/wor216_rotation_20261210/logs/make.log 2>&1
sha256sum bin/athena > /work/mizutaniks/wor216_rotation_20261210/logs/binary.sha256
mpicxx --version | head -1
cat /work/mizutaniks/wor216_rotation_20261210/logs/binary.sha256
