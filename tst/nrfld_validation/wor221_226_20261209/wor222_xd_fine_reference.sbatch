#!/usr/bin/env bash
# Three finer exact-step Gaussian cases to bound the fixed-grid temporal reference.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --job-name=wor222_fine_ref
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor222_fine_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
original=$root/output/wor222_sweep_job359771
binary=$original/build_source/bin/athena
run=$root/output/wor222_fine_ref_job${SLURM_JOB_ID}
mkdir "$run"
cp "$0" "$run/job_script.sbatch"
cp "$root/inputs/wor222_sweep/manifest_extended.csv" "$run/manifest_extended.csv"
cp "$original/binary.sha256" "$run/binary.sha256"
sha256sum -c "$run/binary.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for label in q0p0625 q0p03125 q0p015625; do
  case_dir=$run/case_$label
  mkdir "$case_dir" "$case_dir/output"
  cp "$root/inputs/wor222_sweep/wor222_gaussian_${label}.input" "$case_dir/input.used"
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  cd "$case_dir"
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
  test -s output/wor222_gaussian.uov_x_slice.00001.athdf
  date -Ins > complete.txt
done
date -Ins > "$run/complete.txt"
