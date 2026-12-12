#!/usr/bin/env bash
# Matched N64 outer-SMR accuracy run for convex coarse-plane interpolation.
#SBATCH --job-name=w216_convex_n64
#SBATCH --partition=M-test-a
#SBATCH --nodes=4
#SBATCH --ntasks=128
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/convex_n64_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_COARSE_TANGENT=1
export ATHENA_WOR216_POSITIVE_COARSE_TANGENT=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
binary="$study/source_positive_20261212/bin/athena"
root="$study/littlepi_positive_n64_outer_20261212"
mkdir -p "$root"
cp "$study/error_focus_inputs_20261212/littlepi_post0_mg2.in" "$root/input.used"
sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
  mpirun -outfile-pattern "$root/mpi-%r.log" -np 128 \
    "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
  echo 'returncode=0' > "$root/status.txt"
else
  rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
fi
