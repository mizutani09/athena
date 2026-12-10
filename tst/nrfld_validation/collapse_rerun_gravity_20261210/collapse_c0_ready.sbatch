#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=collapse_rerun_c0
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/c0-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
cd "$root"
out="output_c0_${SLURM_JOB_ID}"
mkdir -p "$out"
scontrol show job "$SLURM_JOB_ID" > "c0_job_${SLURM_JOB_ID}.txt"
sha256sum athena_f173 athinput.collapse_c0 \
  data/eos/tomida_extended_nested.tab \
  data/opacity/semenov_optab_extended_rho_m1p2.h5 \
  > "c0_hashes_${SLURM_JOB_ID}.txt"
printf 'source=f173246c045a6bab40d7fb602157be3df23f40e0\nranks=%s\n' \
  "$SLURM_NTASKS" > "c0_runtime_${SLURM_JOB_ID}.txt"
mpirun -np "$SLURM_NTASKS" ./athena_f173 \
  -i athinput.collapse_c0 -d "$out" > "c0_run_${SLURM_JOB_ID}.log" 2>&1
