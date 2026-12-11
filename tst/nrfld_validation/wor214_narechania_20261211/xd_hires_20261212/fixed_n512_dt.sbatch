#!/usr/bin/env bash
# Fixed N=512, strong-fast timestep check after the main array.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor214_wave_dt
#SBATCH --output=/work/mizutaniks/wor214_wave_hires_20261212/dt_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2021.11 compiler-rt/2024.0.2 oclfpga/2024.0.0
module load compiler/2024.0.2 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor214_wave_hires_20261212
source_dir=$root/source
run=$root/runs/strong_fast_n512_a1e-05_dt8e-05
cd "$source_dir"
sha256sum -c "$root/binary.sha256"
sha256sum -c "$root/pgen.sha256"
cd "$run"
cp "$0" job_script.sbatch
cp "$root/binary.sha256" binary.sha256
cp "$root/pgen.sha256" pgen.sha256
module list 2> modules.log
scontrol show job "$SLURM_JOB_ID" > slurm_job.txt
sha256sum input setup.json > input_setup.sha256
date -Ins > start.txt
/usr/bin/time -v -o resources.txt mpirun -np 8 "$source_dir/bin/athena" -i input \
  > run.log 2> run.err
grep -q 'Terminating on time limit' run.log
test -s narechania_wave.prim.00000.athdf
date -Ins > complete.txt
