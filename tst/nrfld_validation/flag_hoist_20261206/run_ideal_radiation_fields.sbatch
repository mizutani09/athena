#!/bin/bash
# Compare final Er/egas fields from the same two ideal-gas binaries.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --job-name=flag_hoist_rad
#SBATCH --output=/work/mizutaniks/fld_flag_hoist_20261206/rad_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
root=/work/mizutaniks/fld_flag_hoist_20261206
fixed=/work/mizutaniks/fld_final_perf_20261206
old=/work/mizutaniks/wor183/five_x_build_20261128_v1
job=$root/rad_${SLURM_JOB_ID}
mkdir -p "$job"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
hostname > "$job/node.txt"
for variant in baseline candidate; do
  mkdir -p "$job/$variant"
  cd "$job/$variant"
  if [[ $variant == baseline ]]; then binary=$fixed/bin/mhd_fld; else binary=$root/ideal_356988/build/bin/athena; fi
  sha256sum "$binary" > binary.sha256
  srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 1 "$binary" \
    -i "$old/inputs/radiation/athinput.nrfld_performance_ideal_64" \
    time/nlim=16 time/tlim=1.0e99 time/ncycle_out=1000000 \
    problem/dt=1.0e-4 nrfld/smoother=jacobi-rb nrfld/fgmres_restart=10 \
    nrfld/fgmres_mg_predictor_newton_iterations=0 \
    performance/enabled=true performance/warmup=1 \
    output1/dcycle=1000000 output2/variable=uov output2/dcycle=16 \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
done
date -Ins > "$job/complete.txt"
