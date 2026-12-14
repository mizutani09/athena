#!/usr/bin/env bash
# Constant-density, fixed-limiter diffusion regression (12 timesteps).
#SBATCH --job-name=w216_release_const
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_integration_20261215/release_const_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_guard_integration_20261215
out=$root/release_final_constant
binary=$root/release_source/bin/athena
mkdir -p "$out"
sed -E 's/^problem_id = .*/problem_id = w216_release_constant/; s/^nlim = 1$/nlim = 12/; s/^tlim = .*/tlim = 0.0000003000000000000000/; s/^dcycle = 1$/dcycle = 4/; s/^density_high = .*/density_high = 1.0/; s/^fixed_flux_limiter = false$/fixed_flux_limiter = true/' \
  /work/mizutaniks/wor216_guard_highorder_20261214/current_geom_static/input.used \
  > "$out/input.used"
sha256sum "$binary" "$out/input.used" > "$out/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 "$binary" \
  -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
    ! grep -q 'cycle=12' "$out/mpi-0.log"; then exit 1; fi
echo returncode=0 > "$out/status.txt"
