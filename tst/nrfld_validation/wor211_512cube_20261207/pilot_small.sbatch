#!/bin/bash
# Short 64^3 serial diagnostic with the previously built fixed binary.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor211_small_pilot
#SBATCH --output=/work/mizutaniks/wor211_512cube_20261207/pilot_small_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor211_512cube_20261207
job=$root/small_pilot_${SLURM_JOB_ID}
mkdir -p "$job"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
module list 2> "$job/modules.log"
sha256sum "$root/bin/wor211" "$root"/input.* > "$job/input_binary.sha256"
for case in pulse_static pulse_moving static_equilibrium; do
  run=$job/$case
  mkdir -p "$run"
  cd "$run"
  srun --mpi=pmi2 --cpu-bind=cores -n 1 /usr/bin/time \
    -f 'elapsed_s=%e maxrss_kb=%M' -o resources.txt \
    "$root/bin/wor211" -i "$root/input.$case" \
    mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
    time/nlim=3 time/tlim=1.0e99 time/ncycle_out=1000000 \
    output1/dcycle=1000000 output2/dcycle=-1 output3/dcycle=-1 \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
  test -f performance_rank0.json
done
date -Ins > "$job/complete.txt"
