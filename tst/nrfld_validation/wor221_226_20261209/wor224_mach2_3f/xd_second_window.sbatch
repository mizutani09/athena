#!/usr/bin/env bash
# Follow-up required by the predefined 0.05-0.06 s stationarity criteria.
#SBATCH --account=a
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor224_mach2_late2
#SBATCH --output=/work/mizutaniks/wor224_mach2_late_20261210/second_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor224_mach2_late_20261210
first=$root/run_job361438
test -s "$first/complete.txt"
binary=$first/build_source/bin/athena
sha256sum -c "$first/binary.sha256"
run=$root/second_job${SLURM_JOB_ID}
mkdir -p "$run"
cp "$0" "$run/job_script.sbatch"
cp "$first/binary.sha256" "$first/git_provenance.txt" "$run/"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for nx in 256 512; do
  for order in 2 3 3f; do
    name=n${nx}_x${order}
    case_dir=$run/$name
    mkdir -p "$case_dir/output"
    restart=$(find "$first/$name/output" -name '*.final.rst' -print -quit)
    test -s "$restart"
    sed -e "s/^problem_id *=.*/problem_id = wor224_late2_$name/" \
        -e 's/^tlim *=.*/tlim = 0.07/' \
        -e 's/^next_time = 0.050/next_time = 0.060/' \
        "$first/$name/input.used" > "$case_dir/input.used"
    sha256sum "$restart" > "$case_dir/restart.sha256"
    sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
    cd "$case_dir"
    /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
      -r "$restart" -i input.used -d output > stdout.log 2> stderr.log
    grep -q 'Terminating on time limit' stdout.log
    ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
    test "$(find output -name '*.uov_x.*.athdf' | wc -l)" -ge 2
    date -Ins > complete.txt
  done
done
date -Ins > "$run/complete.txt"
