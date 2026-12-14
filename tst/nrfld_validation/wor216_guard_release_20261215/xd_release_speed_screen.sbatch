#!/usr/bin/env bash
# Exploratory same-node paired timing of static-map prototype and block mask.
#SBATCH --job-name=w216_release_speed
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --exclusive
#SBATCH --output=/work/mizutaniks/wor216_guard_integration_20261215/release_speed_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_guard_integration_20261215
old=/work/mizutaniks/wor216_guard_highorder_20261214
input=$old/contrast_10_guard/input.used
mkdir -p "$root/release_speed"
sha256sum "$input" "$old/source_trace/bin/athena" \
  "$root/release_source/bin/athena" > "$root/release_speed/hashes.txt"
for rep in 1 2 3; do
  for mode in map mask; do
    out=$root/release_speed/${mode}_${rep}
    mkdir -p "$out"
    if [[ $mode == map ]]; then
      export ATHENA_WOR216_COARSE_TANGENT=1 ATHENA_WOR216_QUADRATIC_NORMAL=1
      export ATHENA_WOR216_GUARD_QUADRATIC_NORMAL=1
      export ATHENA_WOR216_SKIP_ZERO_GUARD_CACHE=1
      unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
      binary=$old/source_trace/bin/athena
    else
      unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_QUADRATIC_NORMAL \
        ATHENA_WOR216_GUARD_QUADRATIC_NORMAL \
        ATHENA_WOR216_SKIP_ZERO_GUARD_CACHE || :
      export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
      binary=$root/release_source/bin/athena
    fi
    env | grep -E '^(ATHENA_|OMP_|I_MPI_PIN)' | sort > "$out/environment.txt"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 112 "$binary" \
      -i "$input" -d "$out" > "$out/run.log" 2>&1
    if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
        ! grep -q 'cycle=12' "$out/mpi-0.log"; then exit 1; fi
    echo returncode=0 > "$out/status.txt"
  done
done
