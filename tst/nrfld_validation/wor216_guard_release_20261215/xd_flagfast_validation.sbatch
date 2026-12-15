#!/usr/bin/env bash
#SBATCH --job-name=w216_flagfast_valid
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_jv_derivative_20261215/flagfast_validation_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_guard_jv_derivative_20261215
binary=$root/source_flagfast/bin/athena
run_case() {
  local name=$1 ranks=$2 input=$3 expected=$4
  local out=$root/flagfast_$name
  mkdir -p "$out"
  sed -E "s/^problem_id = .*/problem_id = w216_flagfast_$name/" \
    "$input" > "$out/input.used"
  sha256sum "$binary" "$out/input.used" > "$out/hashes.txt"
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
  /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
    mpirun -outfile-pattern "$out/mpi-%r.log" -np "$ranks" "$binary" \
    -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
    ! grep -q "cycle=$expected" "$out/mpi-0.log"; then exit 1; fi
  echo returncode=0 > "$out/status.txt"
}
run_case jv 32 "$root/jv.in" 1
run_case coupled 112 \
  /work/mizutaniks/wor216_guard_highorder_20261214/dyn_adaptive_coupled/input.used 12
