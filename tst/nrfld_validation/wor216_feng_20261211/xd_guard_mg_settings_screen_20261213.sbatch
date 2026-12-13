#!/usr/bin/env bash
#SBATCH --job-name=w216_mg_screen
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_speed_20261213/mg_screen_%j.log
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
for rep in 1 2; do
  if [[ $rep == 1 ]]; then modes=(h0_mg22 h1_mg22 h1_mg11 h1_mg33 h0_mg11);
  else modes=(h0_mg11 h1_mg33 h1_mg11 h1_mg22 h0_mg22); fi
  for mode in "${modes[@]}"; do
    root="$study/mg_${rep}_${mode}"
    mkdir -p "$root"
    cp "$study/inputs/sharp_cube10_smr64.in" "$root/input.used"
    if [[ $mode == h1* ]]; then
      sed -i 's/cache_coefficient_hierarchy = false/cache_coefficient_hierarchy = true/' "$root/input.used"
    fi
    if [[ $mode == *mg11 ]]; then
      sed -i 's/npresmooth = 2/npresmooth = 1/; s/npostsmooth = 2/npostsmooth = 1/' "$root/input.used"
    elif [[ $mode == *mg33 ]]; then
      sed -i 's/npresmooth = 2/npresmooth = 3/; s/npostsmooth = 2/npostsmooth = 3/' "$root/input.used"
    fi
    printf '\n<performance>\nenabled = true\nwarmup = 2\n' >> "$root/input.used"
    sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
    env | grep -E '^(ATHENA_|OMP_|I_MPI_)' | sort > "$root/environment.txt"
    if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
      mpirun -outfile-pattern "$root/mpi-%r.log" -np 112 \
        "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
      echo 'returncode=0' > "$root/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
    fi
  done
done
