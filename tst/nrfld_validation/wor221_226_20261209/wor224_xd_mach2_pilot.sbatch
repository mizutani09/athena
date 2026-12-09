#!/usr/bin/env bash
# Ten-cycle Mach-2 shock PLM/PPM numerical-health pilot at two resolutions.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor224_mach2_pilot
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor224_mach2_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
source_root=/work/mizutaniks/wor218_n8192_20261209/source
run=$root/output/wor224_mach2_pilot_job${SLURM_JOB_ID}
mkdir "$run" "$run/build_source"
cp -a "$source_root/configure.py" "$source_root/Makefile.in" "$source_root/src" "$run/build_source/"
cp "$0" "$run/job_script.sbatch"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
cd "$run/build_source"
/home/mizutaniks/.conda/envs/py311env/bin/python configure.py \
  --prob=nrfld_radiative_shock -nrmgfld -hdf5 -h5double -mpi \
  --nghost=3 --cflag=-O3 > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
binary=$run/build_source/bin/athena
sha256sum "$binary" > "$run/binary.sha256"
for label in n128_plm n128_ppm n256_plm n256_ppm; do
  case_dir=$run/$label
  mkdir "$case_dir" "$case_dir/output"
  cp "$root/inputs/wor224_mach2_pilot/wor224_mach2_${label}.input" "$case_dir/input.used"
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  cd "$case_dir"
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  test -s output/wor224_mach2_${label}.prim_x.00001.athdf
  date -Ins > complete.txt
done
date -Ins > "$run/complete.txt"
