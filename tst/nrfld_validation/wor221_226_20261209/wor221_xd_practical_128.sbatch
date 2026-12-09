#!/usr/bin/env bash
# One diagnostic no-PC width-128 check at the same common 400-iteration cap.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_3d_r128
#SBATCH --output=/work/mizutaniks/wor221_restart_20261210/jobs/practical128_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor221_restart_20261210
binary=$root/output/practical_360896/build_source/bin/athena
run=$root/output/practical_r128_${SLURM_JOB_ID}
mkdir -p "$run/output"
cp "$root/inputs/perf_practical_3d.input" "$run/input.used"
cp "$0" "$run/job_script.sbatch"
sha256sum "$binary" "$run/input.used" > "$run/binary_input.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
cd "$run"
set +e
srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 8 "$binary" \
  -i input.used -d output nrfld/linear_preconditioner=none \
  nrfld/fgmres_restart=128 output1/dcycle=1000000 output2/dcycle=-1 \
  > stdout.log 2> stderr.log
code=$?
set -e
echo "$code" > exit_code.txt
date -Ins > complete.txt
