#!/usr/bin/env bash
# Exploratory longer-window paired comparison; XD may share the node.
#SBATCH --job-name=w216_guard_speed60
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:20:00
#SBATCH --output=/work/mizutaniks/wor216_guard_integration_20261215/speed60_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_guard_integration_20261215
trial=/work/mizutaniks/wor216_guard_jv_derivative_20261215
old=/work/mizutaniks/wor216_guard_highorder_20261214
outroot=$root/release_speed60
mkdir -p "$outroot"
input=$outroot/input.used
sed -E -e 's/^problem_id = .*/problem_id = w216_guard_speed60/' \
  -e 's/^nlim = .*/nlim = 60/' \
  -e 's/^tlim = .*/tlim = 0.0000015/' \
  -e 's/^dcycle = .*/dcycle = 1000/' \
  -e 's/^ncycle_out = .*/ncycle_out = 1000/' \
  "$old/contrast_10_guard/input.used" > "$input"
sha256sum "$input" "$old/source_trace/bin/athena" \
  "$trial/source/bin/athena" > "$outroot/hashes.txt"
for rep in 1 2 3; do
  if [[ $rep == 2 ]]; then order='mask map'; else order='map mask'; fi
  for mode in $order; do
    out=$outroot/${mode}_${rep}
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
      binary=$trial/source/bin/athena
    fi
    env | grep -E '^(ATHENA_|OMP_|I_MPI_PIN)' | sort > "$out/environment.txt"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 112 "$binary" \
      -i "$input" -d "$out" > "$out/run.log" 2>&1
    if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
       ! grep -q 'cycle=60' "$out/mpi-0.log"; then exit 1; fi
    echo returncode=0 > "$out/status.txt"
  done
done
