#!/usr/bin/env bash
# Opt-in guarded interface, unchanged default, coupled FLD, Jv, and adaptive restart.
#SBATCH --job-name=w216_release_final
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_integration_20261215/release_final_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_guard_integration_20261215
old=/work/mizutaniks/wor216_guard_highorder_20261214
binary=$root/release_source/bin/athena
run_case() {
  local ranks=$1 out=$2 input=$3 expected=$4
  mkdir -p "$out"
  sha256sum "$binary" "$input" > "$out/hashes.txt"
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
  /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
    mpirun -outfile-pattern "$out/mpi-%r.log" -np "$ranks" "$binary" \
    -i "$input" -d "$out" > "$out/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out"/mpi-*.log; then exit 1; fi
  if ! grep -q "cycle=$expected" "$out/mpi-0.log"; then exit 1; fi
  echo returncode=0 > "$out/status.txt"
}
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
for name in static adaptive; do
  out=$root/release_final_$name
  mkdir -p "$out"
  sed -E "s/^problem_id = .*/problem_id = w216_release_final_$name/" \
    "$old/current_geom_$name/input.used" > "$out/input.used"
  run_case 32 "$out" "$out/input.used" 1
done
for name in cube10 coupled; do
  out=$root/release_final_$name
  mkdir -p "$out"
  if [[ $name == cube10 ]]; then
    template=$old/contrast_10_guard/input.used
  else
    template=$old/dyn_adaptive_coupled/input.used
  fi
  sed -E "s/^problem_id = .*/problem_id = w216_release_final_$name/" \
    "$template" > "$out/input.used"
  run_case 112 "$out" "$out/input.used" 12
done
out=$root/release_final_jv
mkdir -p "$out"
cp /work/mizutaniks/wor216_guard_scan_20261213/inputs/face_in_w02_jv.in "$out/input.used"
run_case 32 "$out" "$out/input.used" 1
unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE
out=$root/release_final_current
mkdir -p "$out"
sed -E 's/^problem_id = .*/problem_id = w216_release_final_current/' \
  "$old/contrast_10_current/input.used" > "$out/input.used"
run_case 112 "$out" "$out/input.used" 12
