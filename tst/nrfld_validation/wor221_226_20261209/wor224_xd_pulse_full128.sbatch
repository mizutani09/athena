#!/usr/bin/env bash
# Physical-end-time matched pulse comparison at Nx=128, after the 256x8x8 pilot.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --job-name=wor224_pulse128
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor224_pulse128_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
original=$root/output/wor224_pulse_pilot_job359823
binary=$original/build_source/bin/athena
run=$root/output/wor224_pulse_full128_job${SLURM_JOB_ID}
mkdir "$run"
cp "$0" "$run/job_script.sbatch"
cp "$original/binary.sha256" "$run/binary.sha256"
sha256sum -c "$run/binary.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for label in static_plm static_ppm moving_plm moving_ppm; do
  case_dir=$run/$label
  mkdir "$case_dir" "$case_dir/output"
  cp "$root/inputs/wor224_pulse_full128/wor224_pulse_${label}.input" "$case_dir/input.used"
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  cd "$case_dir"
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output > stdout.log 2> stderr.log
  grep -q 'Terminating on time limit' stdout.log
  ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
  test -s output/wor224_pulse_${label}.prim_x_final.00001.athdf
  date -Ins > complete.txt
done
date -Ins > "$run/complete.txt"
