#!/usr/bin/env bash
# Optional root-N1024 + three-level local AMR pilot, same finest dx.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor218_3lev
#SBATCH --output=/work/mizutaniks/wor218_n8192_20261209/jobs/threelevel_%j.out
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
original=/work/mizutaniks/wor100/dropbox/WOR100_Mach5_amr_N4096_20261127/full/cases/mach5/input.used
run=$root/output/fixed_n8192_threelevel_pilot100
test "$SLURM_NTASKS" -eq 128
mkdir -p "$run"
cp "$original" "$run/input_template_from_WOR100"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
sha256sum "$binary" "$run/input_template_from_WOR100" > "$run/input_binary.sha256"
cd "$run"
/usr/bin/time -v -o resources.txt \
  mpirun -np 128 "$binary" -i input_template_from_WOR100 \
  mesh/nx1=1024 mesh/x2min=-11.71875 mesh/x2max=11.71875 \
  mesh/x3min=-11.71875 mesh/x3max=11.71875 mesh/numlevel=4 \
  time/nlim=100 time/tlim=0.04 \
  output1/dcycle=1000000 output2/dt=-1 output3/dt=1e60 output4/dt=1e60 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log
date -Ins > complete.txt
