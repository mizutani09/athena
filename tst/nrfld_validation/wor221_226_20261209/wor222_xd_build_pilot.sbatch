#!/usr/bin/env bash
# Build the fixed-source nrfld_diff binary and test moderate/large diffusion numbers.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor222_gauss_pilot
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor222_build_pilot_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
source_root=/work/mizutaniks/wor218_n8192_20261209/source
run=$root/output/wor222_build_pilot_job${SLURM_JOB_ID}
mkdir "$run"
mkdir "$run/build_source"
mkdir "$run/case_q4" "$run/case_q64"
cp -a "$source_root/configure.py" "$source_root/Makefile.in" "$source_root/src" "$run/build_source/"
cp "$0" "$run/job_script.sbatch"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
sha256sum "$source_root/src/pgen/nrfld_diff.cpp" > "$run/pgen.sha256"
cd "$run/build_source"
/home/mizutaniks/.conda/envs/py311env/bin/python configure.py --prob=nrfld_diff -nrmgfld -hdf5 -mpi --cflag=-O3 > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
binary=$run/build_source/bin/athena
sha256sum "$binary" > "$run/binary.sha256"
for label in q4 q64; do
  case_dir=$run/case_$label
  cp "$root/inputs/wor222_pilot_${label}_v2.input" "$case_dir/input.used"
  mkdir "$case_dir/output"
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  cd "$case_dir"
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
  test -s output/wor222_gaussian.uov_x_slice.00001.athdf
done
date -Ins > "$run/complete.txt"
