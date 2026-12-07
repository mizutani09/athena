#!/bin/bash
# Verify the production input and identical-binary restart before long jobs.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor211_restart_pilot
#SBATCH --output=/work/mizutaniks/wor211_512cube_20261207/restart_pilot_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
root=/work/mizutaniks/wor211_512cube_20261207
job=$root/restart_pilot_${SLURM_JOB_ID}
mkdir -p "$job/first" "$job/second"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
module list 2> "$job/modules.log"
sha256sum "$root/bin/wor211" "$root/production.pulse_static" \
  > "$job/input_binary.sha256"
cd "$job/first"
srun --mpi=pmi2 --cpu-bind=cores -n 1 "$root/bin/wor211" \
  -i "$root/production.pulse_static" \
  mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
  time/nlim=3 time/tlim=1.0e99 time/ncycle_out=1000000 \
  output1/dcycle=1000000 output2/dt=0 output3/dt=0 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
mapfile -t restarts < <(find . -maxdepth 1 -name '*.final.rst' -type f -print)
test "${#restarts[@]}" -eq 1
sha256sum "${restarts[0]}" > restart.sha256
cd "$job/second"
srun --mpi=pmi2 --cpu-bind=cores -n 1 "$root/bin/wor211" \
  -r "$job/first/${restarts[0]}" -i "$root/production.pulse_static" \
  mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
  time/nlim=6 time/tlim=1.0e99 time/ncycle_out=1000000 \
  output1/dcycle=1000000 output2/dt=0 output3/dt=0 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
grep -q 'cycle=6' stdout.log
! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
date -Ins > "$job/complete.txt"
