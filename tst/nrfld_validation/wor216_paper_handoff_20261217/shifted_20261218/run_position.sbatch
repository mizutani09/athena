#!/usr/bin/env bash
#SBATCH --job-name=w216_shifted
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
# Reserve all 224 logical CPUs on one XD P node; XD ignores --exclusive for
# a one-node request. The actual Athena++ MPI command below remains 64 ranks.
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_pulse_20261218/job_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_QUADRATIC_NORMAL || :
root=/work/mizutaniks/wor216_shifted_pulse_20261218
position="${POSITION:?POSITION required}"
for repeat in 1 2 3; do
  if (( repeat == 2 )); then
    grids=(s64 u128 u80 u64 s32 u40 u32)
  else
    grids=(u32 u40 s32 u64 u80 s64 u128)
  fi
  for grid in "${grids[@]}"; do
    key="${position}_${grid}_r${repeat}"
    dir="$root/runs/$key"
    if [[ -f "$dir/status.txt" ]]; then
      echo "skip $key"; continue
    fi
    mkdir -p "$dir"
    cp "$root/inputs/${position}_${grid}.in" "$dir/input.used"
    sha256sum "$dir/input.used" "$root/source/bin/athena" > "$dir/hashes.txt"
    env | grep -E '^(ATHENA_|OMP_)' | sort > "$dir/environment.txt"
    echo "begin $key $(date -u +%FT%TZ) $(hostname)"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$dir/time.txt" \
      mpirun -outfile-pattern "$dir/mpi-%r.log" -np 64 \
      "$root/source/bin/athena" -i "$dir/input.used" -d "$dir" > "$dir/run.log" 2>&1
    if grep -q 'FATAL ERROR' "$dir/mpi-0.log" ||
       [[ $(find "$dir" -name '*.fields.*.athdf' | wc -l) -ne 2 ]]; then
      echo 'invalid_physics_run=1' > "$dir/status.txt"; exit 2
    fi
    printf 'returncode=0\n' > "$dir/status.txt"
    echo "done $key $(date -u +%FT%TZ)"
  done
done
