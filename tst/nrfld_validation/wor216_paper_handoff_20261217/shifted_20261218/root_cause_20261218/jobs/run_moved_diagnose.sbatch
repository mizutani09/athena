#!/usr/bin/env bash
#SBATCH --job-name=w216_moveddiag
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/moveddiag_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1 ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
for mode in original tangent_off guarded; do
  key=diagonal_s64_moved_${mode}
  dir=$root/moved_diagnostic_runs/$key
  mkdir -p "$dir"
  cp $root/profile_inputs/placement_diagonal_s64_moved_diag.in "$dir/input.used"
  if [[ $mode == original ]]; then binary=/work/mizutaniks/wor216_shifted_pulse_20261218/source/bin/athena; unset ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :;
  else binary=$root/guard/source/bin/athena;
    if [[ $mode == tangent_off ]]; then export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=0; unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :;
    else export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1 ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1; fi
  fi
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$dir/environment.txt"
  sha256sum "$dir/input.used" "$binary" > "$dir/hashes.txt"
  if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt mpirun -outfile-pattern 'mpi-%r.log' -np 64 "$binary" -i input.used -d . > run.log 2>&1 ); then rc=0; else rc=$?; fi
  echo returncode=$rc > "$dir/status.txt"
  echo "$key rc=$rc files=$(find "$dir" -name '*.fields.*.athdf' | wc -l)"
done
