#!/usr/bin/env bash
# Field and conservation check for successful 3-D MG restart settings.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_3d_valid
#SBATCH --output=/work/mizutaniks/wor221_restart_20261210/jobs/practical_valid_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_restart_20261210
binary=$root/output/practical_360896/build_source/bin/athena
run=$root/output/practical_validation_${SLURM_JOB_ID}
mkdir -p "$run/runs"
cp "$0" "$run/job_script.sbatch"
sha256sum "$binary" > "$run/binary.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for width in 8 20 64; do
  dir=$run/runs/practical_mg_vcycle_r${width}
  mkdir -p "$dir/output"
  cp "$root/inputs/perf_practical_3d.input" "$dir/input.used"
  cd "$dir"
  sha256sum input.used > input.sha256
  srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 8 "$binary" \
    -i input.used -d output \
    nrfld/linear_preconditioner=mg_vcycle "nrfld/fgmres_restart=$width" \
    performance/enabled=false output1/dcycle=1 \
    output2/dcycle=6 output2/variable=uov \
    > stdout.log 2> stderr.log
  date -Ins > complete.txt
done
date -Ins > "$run/complete.txt"
