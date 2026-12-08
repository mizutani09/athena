#!/usr/bin/env bash
# Timing-only fixed-source pilot; sparse output matches the eventual full run.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor218_sparse
#SBATCH --output=/work/mizutaniks/wor218_n8192_20261209/jobs/sparse_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor218_n8192_20261209
binary=$root/output/fixed_n8192_pilot100/build/build_source/bin/athena
input=$root/output/fixed_n8192_pilot100/cases/mach5/input.used
run=$root/output/fixed_n8192_sparse400
test -f "$root/jobs/pilot_complete.txt"
test "$SLURM_NTASKS" -eq 128
mkdir -p "$run"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
sha256sum "$binary" "$input" > "$run/input_binary.sha256"
cd "$run"
/usr/bin/time -v -o resources.txt \
  mpirun -np 128 "$binary" -i "$input" \
  time/nlim=400 time/tlim=0.04 \
  output1/dcycle=1000000 output2/dt=-1 output3/dt=-1 output4/dt=1e60 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log
date -Ins > complete.txt
