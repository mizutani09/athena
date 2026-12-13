#!/usr/bin/env bash
#SBATCH --job-name=w216_grid_trade
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_speed_20261213/gridfix_%j.log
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
study=/work/mizutaniks/wor216_guard_speed_20261213
binary="$study/source_base/bin/athena"
for rep in 1 2 3; do
  if [[ $rep == 1 ]]; then grids=(uniform64 smr64 uniform128);
  elif [[ $rep == 2 ]]; then grids=(uniform128 uniform64 smr64);
  else grids=(smr64 uniform128 uniform64); fi
  for grid in "${grids[@]}"; do
    if [[ $grid == smr64 ]]; then
      export ATHENA_WOR216_COARSE_TANGENT=1 ATHENA_WOR216_QUADRATIC_NORMAL=1
      export ATHENA_WOR216_GUARD_QUADRATIC_NORMAL=1
    else
      unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_QUADRATIC_NORMAL
      unset ATHENA_WOR216_GUARD_QUADRATIC_NORMAL
    fi
    root="$study/gridfix_${rep}_${grid}"
    mkdir -p "$root"
    cp "$study/inputs/sharp_cube10_${grid}.in" "$root/input.used"
    printf '\n<performance>\nenabled = true\nwarmup = 2\n' >> "$root/input.used"
    sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
    env | grep -E '^(ATHENA_|OMP_|I_MPI_)' | sort > "$root/environment.txt"
    if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
      mpirun -outfile-pattern "$root/mpi-%r.log" -np 64 \
        "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
      echo 'returncode=0' > "$root/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
    fi
  done
done
