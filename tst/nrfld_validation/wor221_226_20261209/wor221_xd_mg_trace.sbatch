#!/usr/bin/env bash
# Standalone MG trace; diagnostic printing excluded from performance timings.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_mg_trace
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor221_mg_trace_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
binary=$root/output/wor222_build_pilot_job359756/build_source/bin/athena
run=$root/output/wor221_mg_trace_job${SLURM_JOB_ID}
test -x "$binary"
mkdir "$run" "$run/output"
cp "$0" "$run/job_script.sbatch"
cp "$root/inputs/wor221_uniform_q16_exact.input" "$run/input.used"
sed -i '/^linear_preconditioner = /d; /^<nrfld>$/a show_defect = true' "$run/input.used"
sha256sum "$binary" > "$run/binary.sha256"
sha256sum "$run/input.used" > "$run/input.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
cd "$run"
/usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
  -i input.used -d output nrfld/linear_solver=mg nrfld/threshold=1e-10 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
test -s output/wor222_gaussian.uov_x_slice.00001.athdf
date -Ins > complete.txt
