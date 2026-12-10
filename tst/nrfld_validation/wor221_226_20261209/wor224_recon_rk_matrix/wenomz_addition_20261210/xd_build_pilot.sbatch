#!/usr/bin/env bash
# Build the isolated WENO-MZ source and test the four 20-step combinations.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor224_wenomz_pilot
#SBATCH --output=/work/mizutaniks/wor224_wenomz_20261210/jobs/pilot_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor224_wenomz_20261210
run=$root/output/pilot_job${SLURM_JOB_ID}
mkdir -p "$run/build_source"
cp "$0" "$run/job_script.sbatch"
cd "$root/source"
sha256sum -c source.tar.gz.sha256 > "$run/source_archive_check.txt"
tar -xzf "$root/source/source.tar.gz" -C "$run/build_source"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
printf 'source_commit=ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e\nsource_tree=496ec9e92483946e26b319bac72d81449b4a1792\n' > "$run/git_provenance.txt"
cd "$run/build_source"
/home/mizutaniks/.conda/envs/py311env/bin/python configure.py \
  --prob=nrfld_advect_radiation_pulse -nrmgfld -hdf5 -h5double -mpi \
  --nghost=3 --cflag=-O3 > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
binary=$run/build_source/bin/athena
sha256sum "$binary" > "$run/binary.sha256"
for rk in rk2 rk3; do
  for frame in static moving; do
    label=${frame}_wenomz_${rk}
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
date -Ins > "$run/complete.txt"
