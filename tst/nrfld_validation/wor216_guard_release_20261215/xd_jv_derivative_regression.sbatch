#!/usr/bin/env bash
#SBATCH --job-name=w216_jv_deriv_reg
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_jv_derivative_20261215/regression_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_guard_jv_derivative_20261215
old=/work/mizutaniks/wor216_guard_highorder_20261214
binary=$root/source/bin/athena
run_case() {
  local name=$1 template=$2 enabled=$3
  local out=$root/$name
  mkdir -p "$out"
  sed -E "s/^problem_id = .*/problem_id = w216_jv_deriv_$name/" \
    "$template" > "$out/input.used"
  if [[ $enabled == 1 ]]; then
    export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
  else
    unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
  fi
  sha256sum "$binary" "$out/input.used" > "$out/hashes.txt"
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
  /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
    mpirun -outfile-pattern "$out/mpi-%r.log" -np 112 "$binary" \
    -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
    ! grep -q 'cycle=12' "$out/mpi-0.log"; then exit 1; fi
  echo returncode=0 > "$out/status.txt"
}
run_case cube10 "$old/contrast_10_guard/input.used" 1
run_case coupled "$old/dyn_adaptive_coupled/input.used" 1
run_case default_off "$old/contrast_10_current/input.used" 0
