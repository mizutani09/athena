#!/usr/bin/env bash
# Fixed late-time Mach 2 shock comparison, six original final restarts.
#SBATCH --account=a
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor224_mach2_late
#SBATCH --output=/work/mizutaniks/wor224_mach2_late_20261210/job_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor224_mach2_late_20261210
run=$root/run_job${SLURM_JOB_ID}
mkdir -p "$run/build_source"
cp "$0" "$run/job_script.sbatch"
cd "$root"
sha256sum -c source.sha256 > "$run/source_archive_check.txt"
tar -xzf source_9122b534.tar.gz -C "$run/build_source"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
printf 'source_commit=9122b534636eeeaacf5315cda2abb40b5777bd46\nsource_tree=e422a2b834c3f7b4c62900a2f9540a0d41bf6350\n' > "$run/git_provenance.txt"
cd "$run/build_source"
/home/mizutaniks/.conda/envs/py311env/bin/python configure.py \
  --prob=nrfld_radiative_shock -nrmgfld -hdf5 -h5double -mpi \
  --nghost=3 --cflag=-O3 > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
binary=$run/build_source/bin/athena
sha256sum "$binary" > "$run/binary.sha256"
for nx in 256 512; do
  for order in 2 3 3f; do
    name=n${nx}_x${order}
    stage=$root/$name
    case_dir=$run/$name
    mkdir -p "$case_dir/output"
    cp "$stage/input.used" "$case_dir/input.used"
    cp "$stage/original_input.sha256" "$stage/original_restart.sha256" "$case_dir/"
    sha256sum "$stage/start_0p05.rst" > "$case_dir/restart.sha256"
    cd "$case_dir"
    /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
      -r "$stage/start_0p05.rst" -i input.used -d output \
      > stdout.log 2> stderr.log
    grep -q 'Terminating on time limit' stdout.log
    ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
    test "$(find output -name '*.uov_x.*.athdf' | wc -l)" -ge 2
    date -Ins > complete.txt
  done
done
date -Ins > "$run/complete.txt"
