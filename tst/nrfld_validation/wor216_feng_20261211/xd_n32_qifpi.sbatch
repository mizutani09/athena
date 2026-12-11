#!/usr/bin/env bash
#SBATCH --job-name=wor216_qifpi32
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_20261211/batch_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
# XD's current site initializer reports a missing optional vtune module
# even though the compiler/MPI modules load. Check mpirun after sourcing.
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
command -v mpirun
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_WOR216_COARSE_TANGENT=1
export ATHENA_WOR216_QUADRATIC_NORMAL=1
export WOR216_SOURCE_COMMIT=b644e8d530796dad3a37ee0856331e2afb935edb
export WOR216_SRC_TREE=233a29b4e8f5bba537aec4f206d24e0dbea2bc3b
root=/work/mizutaniks/wor216_exact_jv_20261211
out=/work/mizutaniks/wor216_feng_20261211/n32_qifpi_cellavg
python3 "$root/run_rotation.py" --mode 1 1 1 --lengths 1 1.75 1.75 \
  --normal 1 --n 32 --kind smr_on --block-size 8 --ranks 32 \
  --binary "$root/source/bin/athena" --out "$out" </dev/null
