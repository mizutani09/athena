#!/usr/bin/env bash
# Verify exact fixed timesteps for the static-gas only-radiation Gaussian test.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor222_fixed_pilot
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor222_fixed_pilot_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
binary=$root/output/wor222_build_pilot_job359756/build_source/bin/athena
run=$root/output/wor222_fixed_pilot_job${SLURM_JOB_ID}
test "$SLURM_NTASKS" -eq 8
test -x "$binary"
mkdir "$run"
cp "$0" "$run/job_script.sbatch"
sha256sum "$binary" > "$run/binary.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for label in q4 q64; do
  case_dir=$run/case_$label
  mkdir "$case_dir" "$case_dir/output"
  cp "$root/inputs/wor222_pilot_${label}_fixed.input" "$case_dir/input.used"
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  cd "$case_dir"
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
  test -s output/wor222_gaussian.uov_x_slice.00001.athdf
done
date -Ins > "$run/complete.txt"
