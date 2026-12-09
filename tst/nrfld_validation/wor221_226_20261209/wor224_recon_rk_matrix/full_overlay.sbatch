#!/usr/bin/env bash
# All eight reconstruction × RK choices, each in static and moving frames.
# Submit with --dependency=afterok:<successful overlay pilot job>.
#SBATCH --account=a
#SBATCH --partition=P-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=05:00:00
#SBATCH --job-name=wor224_recon_full
#SBATCH --output=/work/mizutaniks/wor224_recon_rk_matrix_20261209/jobs/full_overlay_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor224_recon_rk_matrix_20261209
pilot=$root/output/pilot_overlay_job360323
test -s "$pilot/complete.txt"
binary=$pilot/build_source/bin/athena
run=$root/output/full_overlay_job${SLURM_JOB_ID}
mkdir -p "$run"
cp "$0" "$run/job_script.sbatch"
cp "$pilot/binary.sha256" "$run/binary.sha256"
cp "$pilot/git_provenance.txt" "$run/git_provenance.txt"
cp "$pilot/configure.log" "$run/configure.log"
cp "$pilot/modules.log" "$run/build_modules.log"
sha256sum -c "$run/binary.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
alloc_cpus=$(grep -o 'NumCPUs=[0-9]*' "$run/slurm_job.txt" | head -1 | cut -d= -f2)
if [[ -z "$alloc_cpus" ]] || (( alloc_cpus < 8 )); then
  echo "Invalid Slurm allocation: requested 8 MPI ranks, allocated ${alloc_cpus:-unknown} CPUs" >&2
  exit 74
fi
for combo in 3_rk2 3_rk3 3f_rk2 3f_rk3 3c_rk2 3c_rk3 wenoz_rk2 wenoz_rk3; do
  for frame in static moving; do
    label=${frame}_${combo}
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
done
date -Ins > "$run/complete.txt"
