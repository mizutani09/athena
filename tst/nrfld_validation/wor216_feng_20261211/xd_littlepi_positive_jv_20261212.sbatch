#!/usr/bin/env bash
# Matched one-step global Jacobian diagnostic, centered little-Pi vs convex.
#SBATCH --job-name=w216_convex_jv
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/convex_jv_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_COARSE_TANGENT=1
unset ATHENA_WOR216_QUADRATIC_NORMAL || :
study=/work/mizutaniks/wor216_feng_lambda_20261211
binary="$study/source_positive_20261212/bin/athena"
for mode in centered convex; do
  root="$study/littlepi_positive_jv_${mode}_20261212"
  mkdir -p "$root"
  cp "$study/error_focus_inputs_20261212/convex_n32_jv.in" "$root/input.used"
  sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
  if [[ $mode == convex ]]; then
    export ATHENA_WOR216_POSITIVE_COARSE_TANGENT=1
  else
    unset ATHENA_WOR216_POSITIVE_COARSE_TANGENT || :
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
