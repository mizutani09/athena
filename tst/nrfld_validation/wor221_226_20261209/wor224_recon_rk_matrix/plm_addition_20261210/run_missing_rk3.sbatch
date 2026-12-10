#!/usr/bin/env bash
# Only the two missing xorder=2/RK3 frames; xorder=2/RK2 is archived already.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor224_plm_rk3
#SBATCH --output=/work/mizutaniks/wor224_plm_rk3_20261210/jobs/plm_rk3_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor224_plm_rk3_20261210
binary=/work/mizutaniks/wor224_recon_rk_matrix_20261209/output/pilot_overlay_job360323/build_source/bin/athena
expected_sha=32df02c482babb21753062f249dfce465e933a119594f3fa10d8425291177949
actual_sha=$(sha256sum "$binary" | awk '{print $1}')
if [[ "$actual_sha" != "$expected_sha" ]]; then
  echo "Binary SHA mismatch" >&2
  exit 4
fi
run=$root/output/job${SLURM_JOB_ID}
mkdir -p "$run"
cp "$0" "$run/job_script.sbatch"
sha256sum "$binary" > "$run/binary.sha256"
printf '%s\n' 'Overlay src tree e422a2b834c3f7b4c62900a2f9540a0d41bf6350; source commit afe653f3c7a3fed34e61d21d9f593b53d7110cc8.' > "$run/git_provenance.txt"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
alloc_cpus=$(grep -o 'NumCPUs=[0-9]*' "$run/slurm_job.txt" | head -1 | cut -d= -f2)
if [[ -z "$alloc_cpus" ]] || (( alloc_cpus < 8 )); then
  echo "Invalid Slurm allocation: ${alloc_cpus:-unknown} CPUs" >&2
  exit 74
fi
for frame in static moving; do
  label=${frame}_2_rk3
  case_dir=$run/$label
  mkdir -p "$case_dir/output"
  cp "$root/inputs/$label.input" "$case_dir/input.used"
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
