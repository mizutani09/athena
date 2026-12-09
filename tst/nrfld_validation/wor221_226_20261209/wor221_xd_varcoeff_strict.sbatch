#!/usr/bin/env bash
# Strict discrete reference of the same one-step limiter-active AMR problem.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_varstrict
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor221_varstrict_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
binary=$root/output/wor221_amr_job359805/build_source/bin/athena
input=$root/inputs/wor221_varcoeff_strict.input
run=$root/output/wor221_varcoeff_strict_job${SLURM_JOB_ID}
test -x "$binary"
test -s "$input"
mkdir "$run" "$run/output"
cp "$0" "$run/job_script.sbatch"
cp "$input" "$run/input.used"
sha256sum "$binary" "$input" > "$run/binary_input.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
cd "$run"
date -Ins > start.txt
/usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
  -i input.used -d output > stdout.log 2> stderr.log
date -Ins > end.txt
grep -q 'Terminating on cycle limit' stdout.log
test -s output/wor221_varcoeff_strict.fields.00001.athdf
date -Ins > complete.txt
