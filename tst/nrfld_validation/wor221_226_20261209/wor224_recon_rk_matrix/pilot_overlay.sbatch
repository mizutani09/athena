#!/usr/bin/env bash
# Builds the isolated 3f/WENO-Z overlay and checks 20 steps per combination.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor224_overlay_pilot
#SBATCH --output=/work/mizutaniks/wor224_recon_rk_matrix_20261209/jobs/pilot_overlay_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor224_recon_rk_matrix_20261209
archive=$root/source/wor224_overlay_source.tar.gz
run=$root/output/pilot_overlay_job${SLURM_JOB_ID}
mkdir -p "$run/build_source"
cp "$0" "$run/job_script.sbatch"
sha256sum -c "$archive.sha256" > "$run/source_archive_check.txt"
tar -xzf "$archive" -C "$run/build_source"
cp "$root/source/git_provenance.txt" "$run/git_provenance.txt"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
cd "$run/build_source"
/home/mizutaniks/.conda/envs/py311env/bin/python configure.py \
  --prob=nrfld_advect_radiation_pulse -nrmgfld -hdf5 -h5double -mpi \
  --nghost=3 --cflag=-O3 > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
binary=$run/build_source/bin/athena
sha256sum "$binary" > "$run/binary.sha256"
for combo in 3f_rk2 3f_rk3 wenoz_rk2 wenoz_rk3; do
  for frame in static moving; do
    label=${frame}_${combo}
    case_dir=$run/$label
    mkdir -p "$case_dir/output"
    cp "$root/inputs/pilot/$label.input" "$case_dir/input.used"
    sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
    cd "$case_dir"
    /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
      -i input.used -d output > stdout.log 2> stderr.log
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
    test -s "output/wor224_matrix_${label}.uov_x_final.00001.athdf"
    date -Ins > complete.txt
  done
done
# The original 3/rk2 path should remain a valid control in this overlay binary.
label=static_3_rk2
case_dir=$run/$label
mkdir -p "$case_dir/output"
cp "$root/inputs/pilot/$label.input" "$case_dir/input.used"
cd "$case_dir"
/usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
  -i input.used -d output > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
test -s "output/wor224_matrix_${label}.uov_x_final.00001.athdf"
date -Ins > complete.txt
date -Ins > "$run/complete.txt"
