#!/usr/bin/env bash
#SBATCH --job-name=wor216_qifpi_controls
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_integrated_20261211/batch_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
unset ATHENA_WOR216_FENG_QIF_PI ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_COARSE_TANGENT
export WOR216_SOURCE_COMMIT=d960ce6550e981fdf1aea7512e826f651629f25e
export WOR216_SRC_TREE=834616489c284e402813ed33012ff424230932c1
root=/work/mizutaniks/wor216_exact_jv_20261211
study=/work/mizutaniks/wor216_feng_integrated_20261211
for n in 32 64; do
  python3 "$root/run_rotation.py" --mode 1 1 1 --lengths 1 1.75 1.75 \
    --normal 1 --n "$n" --kind smr_on --block-size 8 --ranks 32 \
    --binary "$study/source/bin/athena" --out "$study/n${n}_current_control" </dev/null
done
