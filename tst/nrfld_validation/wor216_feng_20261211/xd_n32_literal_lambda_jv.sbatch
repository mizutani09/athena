#!/usr/bin/env bash
#SBATCH --job-name=wor216_lambda_jv32
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/batch_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_WOR216_FENG_QIF_LAMBDA=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
study=/work/mizutaniks/wor216_feng_lambda_20261211
mkdir -p "$study/n32_literal_lambda_jv"
mpirun -outfile-pattern "$study/n32_literal_lambda_jv/mpi-%r.log" -np 32 \
  "$study/source/bin/athena" -i /work/mizutaniks/wor216_feng_20261211/jacobian_input.used \
  -d "$study/n32_literal_lambda_jv" >"$study/n32_literal_lambda_jv/run.log" 2>&1
