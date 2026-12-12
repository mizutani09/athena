#!/usr/bin/env bash
# Same refined volume, moved from center slab to periodic outer slabs.
#SBATCH --job-name=w216_outer_pilot
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/outer_pilot_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_QUADRATIC_NORMAL=1 ATHENA_WOR216_COARSE_TANGENT=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/error_focus_outer_pilot_20261212"
binary="$study/source_direct_20261212/bin/athena"
input="$study/error_focus_inputs_20261212/varcoeff10_outer_pilot.in"
mkdir -p "$root"; cp "$input" "$root/input.used"
sha256sum "$binary" "$root/input.used" > "$root/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
if /usr/bin/time -f 'wall_seconds=%e' -o "$root/time.txt" \
  mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
    "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
  echo 'returncode=0' > "$root/status.txt"
else
  rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
fi
