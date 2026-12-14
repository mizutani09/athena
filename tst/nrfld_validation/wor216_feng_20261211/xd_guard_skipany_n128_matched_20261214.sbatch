#!/usr/bin/env bash
# Matched 224 ranks on two P-test nodes to isolate guard-mask initialization.
#SBATCH --job-name=w216_skipany_match
#SBATCH --partition=P-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_highorder_20261214/skipanymatch_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_COARSE_TANGENT=1
export ATHENA_WOR216_QUADRATIC_NORMAL=1
export ATHENA_WOR216_GUARD_QUADRATIC_NORMAL=1
export ATHENA_WOR216_SKIP_ZERO_GUARD_CACHE=1
study=/work/mizutaniks/wor216_guard_highorder_20261214
binary=$study/source_trace/bin/athena
root=$study/n128_guard_skipany_matched
mkdir -p "$root"
sed -E 's/^problem_id = .*/problem_id = wor216_n128_guard_skipany_matched/' \
  "$study/n128_main_guard/input.used" > "$root/input.used"
sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
  mpirun -outfile-pattern "$root/mpi-%r.log" -np 224 "$binary" \
  -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
  echo returncode=0 > "$root/status.txt"
else
  rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
fi
