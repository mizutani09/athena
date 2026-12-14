#!/usr/bin/env bash
# One-step coarse/fine common-face flux and energy ledger.
#SBATCH --job-name=w216_release_flux
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_integration_20261215/release_flux_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
export ATHENA_NRFLD_INTERFACE_LEDGER=1 ATHENA_NRFLD_ENERGY_LEDGER=1
root=/work/mizutaniks/wor216_guard_integration_20261215
out=$root/release_final_flux
binary=$root/release_source/bin/athena
mkdir -p "$out"
sed -E 's/^problem_id = .*/problem_id = w216_release_flux/' \
  /work/mizutaniks/wor216_guard_scan_20261213/inputs/face_in_w02_jv.in \
  > "$out/input.used"
sha256sum "$out/input.used" "$binary" > "$out/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 "$binary" \
  -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
    ! grep -q 'cycle=1' "$out/mpi-0.log"; then exit 1; fi
echo returncode=0 > "$out/status.txt"
