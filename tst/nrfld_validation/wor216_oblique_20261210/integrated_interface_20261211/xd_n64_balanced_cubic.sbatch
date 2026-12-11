#!/usr/bin/env bash
#SBATCH --job-name=wor216_balcubic
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_balanced_cubic_20261211/batch_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_WOR216_BALANCED_CUBIC_NORMAL=1
export ATHENA_WOR216_COARSE_TANGENT=1
export WOR216_SOURCE_COMMIT=e639bbfc52a07a9bb96d0e48d399a5129c93dc4c
export WOR216_SRC_TREE=9eb9240f15373057d11098ea96f283acbac9c065
root=/work/mizutaniks/wor216_balanced_cubic_20261211
python3 "$root/run_rotation.py" --mode 1 1 1 --lengths 1 1.75 1.75 \
  --normal 1 --n 64 --kind smr_on --block-size 8 --ranks 32 \
  --binary "$root/source/bin/athena" --out "$root/n64_balanced" </dev/null
