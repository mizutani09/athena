#!/usr/bin/env bash
# Compare the curated source with the validated prototype and unchanged default.
#SBATCH --job-name=w216_release_pilot
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_integration_20261215/release_pilot_%j.log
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
for case_name in static adaptive cube10 current; do
  unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
  if [[ $case_name != current ]]; then
    export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
  fi
  if [[ $case_name == static || $case_name == adaptive ]]; then
    template=$old/current_geom_$case_name/input.used
    ranks=32
  elif [[ $case_name == current ]]; then
    template=$old/contrast_10_current/input.used
    ranks=112
  else
    template=$old/contrast_10_guard/input.used
    ranks=112
  fi
  out=$root/release_$case_name
  mkdir -p "$out"
  sed -E "s/^problem_id = .*/problem_id = w216_release_${case_name}/" \
    "$template" > "$out/input.used"
  sha256sum "$out/input.used" "$binary" > "$out/hashes.txt"
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
  mpirun -outfile-pattern "$out/mpi-%r.log" -np "$ranks" "$binary" \
    -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out"/mpi-*.log; then exit 1; fi
  echo returncode=0 > "$out/status.txt"
done
