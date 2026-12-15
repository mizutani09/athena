#!/usr/bin/env bash
# Deliberately cap Newton at one iteration to exercise full-solve retry.
# This is a control-flow test, not a valid physical result.
#SBATCH --job-name=w216_flagfast_retry
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=80G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_jv_derivative_20261215/flagfast_retry_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_guard_jv_derivative_20261215
out=$root/flagfast_retry_path
mkdir -p "$out"
binary=$root/source_flagfast/bin/athena
cp "$root/jv.in" "$out/input.used"
sha256sum "$binary" "$out/input.used" > "$out/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
set +e
mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 "$binary" \
  -i "$out/input.used" -d "$out" \
  nrfld/global_jacobian_check=false nrfld/nr_max_iterations=1 \
  nrfld/failure_policy=warn_keep_old > "$out/run.log" 2>&1
status=$?
set -e
printf 'exit_code=%d\n' "$status" > "$out/status.txt"
grep -q '\[NR_TANGENTIAL_FULL_RETRY\]' "$out/mpi-0.log"
