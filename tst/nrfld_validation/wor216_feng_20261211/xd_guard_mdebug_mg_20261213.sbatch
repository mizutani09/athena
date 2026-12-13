#!/usr/bin/env bash
#SBATCH --job-name=w216_mdebug_mg
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --exclusive
#SBATCH --output=/work/mizutaniks/wor216_guard_speed_20261213/mdebug_mg_%j.log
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
for rep in 1 2 3 4 5; do
  if (( rep % 2 == 0 )); then modes=(mg11 mg22); else modes=(mg22 mg11); fi
  if (( rep % 2 == 0 )); then problems=(sharp_cube10 cube10); else problems=(cube10 sharp_cube10); fi
  for problem in "${problems[@]}"; do
    for mode in "${modes[@]}"; do
      root="$study/dedicated_${problem}_${rep}_${mode}"
      mkdir -p "$root"
      cp "$study/inputs/${problem}_smr64.in" "$root/input.used"
      if [[ $mode == mg11 ]]; then
        sed -i 's/npresmooth = 2/npresmooth = 1/; s/npostsmooth = 2/npostsmooth = 1/' "$root/input.used"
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
done
