#!/usr/bin/env bash
#SBATCH --job-name=wor216_littlepi_jv
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_20261211/batch_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_WOR216_COARSE_TANGENT=1
unset ATHENA_WOR216_QUADRATIC_NORMAL
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_feng_20261211
mkdir -p "$root/littlepi_jv"
mpirun -outfile-pattern "$root/littlepi_jv/mpi-%r.log" -np 32 \
  /work/mizutaniks/wor216_exact_jv_20261211/source/bin/athena \
  -i "$root/jacobian_input.used" -d "$root/littlepi_jv" \
  > "$root/littlepi_jv/run.log" 2>&1
