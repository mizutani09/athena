#!/usr/bin/env bash
# Controlled numerical comparison: same source, grid volume, and physical problem.
#SBATCH --job-name=w216_outer_100x
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/outer_100x_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
study=/work/mizutaniks/wor216_feng_lambda_20261211
binary="$study/source_direct_20261212/bin/athena"

for placement in center outer; do
for method in current cellavg_pi; do
  input="$study/error_focus_inputs_20261212/varcoeff100_${placement}_post0.in"
  root="$study/error_focus_100x_${placement}_${method}_20261212"
  mkdir -p "$root"
  cp "$input" "$root/input.used"
  sha256sum "$binary" "$root/input.used" > "$root/hashes.txt"
  if [[ $method == cellavg_pi ]]; then
    export ATHENA_WOR216_QUADRATIC_NORMAL=1 ATHENA_WOR216_COARSE_TANGENT=1
  else
    unset ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_COARSE_TANGENT || :
  fi
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
  if /usr/bin/time -f 'wall_seconds=%e' -o "$root/time.txt" \
    mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
      "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
    echo 'returncode=0' > "$root/status.txt"
  else
    rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
  fi
done

done
