#!/usr/bin/env bash
# One-step output comparison with diagnostic zero-placeholder mask ablation.
#SBATCH --job-name=w216_guard_cmp
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_highorder_20261214/skipcompare_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_COARSE_TANGENT=1 ATHENA_WOR216_QUADRATIC_NORMAL=1
export ATHENA_WOR216_GUARD_QUADRATIC_NORMAL=1 ATHENA_WOR216_TRACE_GUARD=1
study=/work/mizutaniks/wor216_guard_highorder_20261214
binary="$study/source_trace/bin/athena"
for mode in before skip; do
  unset ATHENA_WOR216_SKIP_ZERO_GUARD_CACHE || :
  if [[ $mode == skip ]]; then export ATHENA_WOR216_SKIP_ZERO_GUARD_CACHE=1; fi
  for geometry in static adaptive; do
    root="$study/skipcompare_${mode}_${geometry}"
    mkdir -p "$root"
    sed -E "s/^problem_id = .*/problem_id = w216_skipcompare_${mode}_${geometry}/; s/^dcycle = 1000$/dcycle = 1/" \
      "$study/trace_${geometry}/input.used" > "$root/input.used"
    sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
    env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
    if mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 "$binary" \
      -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
      echo returncode=0 > "$root/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$root/status.txt"
    fi
  done
done
