#!/usr/bin/env bash
#SBATCH --job-name=wor216_qiflambda32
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
export WOR216_SOURCE_COMMIT=611e5c2dc161bef8daf4ef5bc0ff79076cf76d79
export WOR216_SRC_TREE=0b7f5c7e76deb0e654b5a7e11d7eac45d7a149c7
root=/work/mizutaniks/wor216_exact_jv_20261211
study=/work/mizutaniks/wor216_feng_lambda_20261211
export ATHENA_WOR216_FENG_QIF_LAMBDA=1
for ranks in 32 16; do
  python3 "$root/run_rotation.py" --mode 1 1 1 --lengths 1 1.75 1.75 \
    --normal 1 --n 32 --kind smr_on --block-size 8 --ranks "$ranks" \
    --binary "$study/source/bin/athena" \
    --out "$study/n32_literal_lambda_r${ranks}" </dev/null
done
unset ATHENA_WOR216_FENG_QIF_LAMBDA
python3 "$root/run_rotation.py" --mode 1 1 1 --lengths 1 1.75 1.75 \
  --normal 1 --n 32 --kind smr_on --block-size 8 --ranks 32 \
  --binary "$study/source/bin/athena" \
  --out "$study/n32_current_control" </dev/null
