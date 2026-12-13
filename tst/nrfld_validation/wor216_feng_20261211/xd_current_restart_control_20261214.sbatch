#!/usr/bin/env bash
# Matched current-stencil control for the guarded static restart discrepancy.
#SBATCH --job-name=w216_curr_rst
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_highorder_20261214/current_restart_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_GUARD_QUADRATIC_NORMAL ATHENA_WOR216_CUBIC_NORMAL || :
study=/work/mizutaniks/wor216_guard_highorder_20261214
binary=/work/mizutaniks/wor216_guard_speed_20261213/source_base/bin/athena
base=/work/mizutaniks/wor216_guard_speed_20261213/inputs/sharp_cube10_smr64.in
root="$study/restart_current_static"
mkdir -p "$root/direct" "$root/resumed"
cp "$base" "$root/input.used"
sed -i -E 's/^problem_id = .*/problem_id = w216_restart_current/; s/^dcycle = 1000$/dcycle = 4/; s/^nlim = 1000$/nlim = 12/' "$root/input.used"
sed -i '/<output2>/i <output3>\nfile_type = rst\ndcycle = 4\n' "$root/input.used"
sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
if mpirun -outfile-pattern "$root/direct/mpi-%r.log" -np 112 "$binary" \
     -i "$root/input.used" -d "$root/direct" >"$root/direct/run.log" 2>&1; then
  echo returncode=0 > "$root/direct/status.txt"
else
  rc=$?; echo "returncode=$rc" > "$root/direct/status.txt"; exit "$rc"
fi
checkpoint=$(find "$root/direct" -maxdepth 1 -name '*.rst' | sort | head -1)
echo "$checkpoint" > "$root/checkpoint.txt"
if mpirun -outfile-pattern "$root/resumed/mpi-%r.log" -np 112 "$binary" \
     -r "$checkpoint" -d "$root/resumed" time/nlim=12 >"$root/resumed/run.log" 2>&1; then
  echo returncode=0 > "$root/resumed/status.txt"
else
  rc=$?; echo "returncode=$rc" > "$root/resumed/status.txt"; exit "$rc"
fi
