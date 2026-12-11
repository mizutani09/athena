#!/usr/bin/env bash
#SBATCH --job-name=wor216_cubic
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_cubic_normal_20261211/batch_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_WOR216_CUBIC_NORMAL=1
export ATHENA_WOR216_COARSE_TANGENT=1
export WOR216_SOURCE_COMMIT=9a77daed9138c622a7c3f9b329c08371e0eaaef9
export WOR216_SRC_TREE=50a185a7d3e474b88b164a341e7232dd9ca4a3a4
root=/work/mizutaniks/wor216_cubic_normal_20261211
python3 "$root/run_rotation.py" --mode 1 1 1 --lengths 1 1.75 1.75 \
  --normal 1 --n 64 --kind smr_on --block-size 8 --ranks 32 \
  --binary "$root/source/bin/athena" --out "$root/n64_cubic" </dev/null
