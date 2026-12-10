#!/usr/bin/env bash
# Submit once for rk2 and once for rk3, after the pilot completes.
#SBATCH --account=a
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor224_wenomz_full
#SBATCH --output=/work/mizutaniks/wor224_wenomz_20261210/jobs/full_%j.out
set -euo pipefail
rk=${1:?rk2 or rk3 required}
pilot_job=${2:?pilot job ID required}
case "$rk" in rk2|rk3) ;; *) exit 2;; esac
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor224_wenomz_20261210
pilot=$root/output/pilot_job${pilot_job}
test -s "$pilot/complete.txt"
binary=$pilot/build_source/bin/athena
sha256sum -c "$pilot/binary.sha256"
run=$root/output/full_${rk}_job${SLURM_JOB_ID}
mkdir -p "$run"
cp "$0" "$run/job_script.sbatch"
cp "$pilot/binary.sha256" "$run/binary.sha256"
cp "$pilot/git_provenance.txt" "$run/git_provenance.txt"
cp "$pilot/configure.log" "$run/configure.log"
cp "$pilot/modules.log" "$run/build_modules.log"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
alloc_cpus=$(grep -o 'NumCPUs=[0-9]*' "$run/slurm_job.txt" | head -1 | cut -d= -f2)
if [[ -z "$alloc_cpus" ]] || (( alloc_cpus < 8 )); then
  echo "Invalid Slurm allocation: ${alloc_cpus:-unknown} CPUs" >&2
  exit 74
fi
for frame in static moving; do
  label=${frame}_wenomz_${rk}
  case_dir=$run/$label
  mkdir -p "$case_dir/output"
  cp "$root/inputs/full/$label.input" "$case_dir/input.used"
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  cd "$case_dir"
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output > stdout.log 2> stderr.log
  grep -q 'Terminating on time limit' stdout.log
  ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
  test -s "output/wor224_matrix_${label}.uov_x_final.00001.athdf"
  date -Ins > complete.txt
done
date -Ins > "$run/complete.txt"
