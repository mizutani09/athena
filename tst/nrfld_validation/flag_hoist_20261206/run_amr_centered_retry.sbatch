#!/bin/bash
# Retry the Test-C centered-face mode with its supported flag.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --job-name=flag_hoist_amr_fix
#SBATCH --output=/work/mizutaniks/fld_flag_hoist_20261206/amr_centered_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE=1
export ATHENA_NRFLD_CONSERVATIVE_SHARED_COEFF=1
export ATHENA_NRFLD_CENTERED_FACE_TRIAL=1
export ATHENA_NRFLD_EXPERIMENTAL_SERIES_RESISTANCE=1
export ATHENA_NRFLD_CONSERVATIVE_DIFFERENCE_JV=0
root=/work/mizutaniks/fld_flag_hoist_20261206
job=$root/amr_centered_${SLURM_JOB_ID}
mkdir -p "$job"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
hostname > "$job/node.txt"
for variant in baseline candidate; do
  run=$job/${variant}
  mkdir -p "$run"
  cd "$run"
  srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 2 \
    "$root/amr_356989/$variant/bin/athena" \
    -i "$root/athinput.wor201_interface_amr_static_20261203" \
    output2/dcycle=1 time/nlim=2 time/ncycle_out=1000000 \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
done
date -Ins > "$job/complete.txt"
