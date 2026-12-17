#!/usr/bin/env bash
# One-step AMR Schur correction handoff: post_schur_smooth=0 versus 16.
#SBATCH --job-name=w216_handoff
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=60G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/handoff_guard_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_multinode_20261216
binary=$root/guardface_source/bin/athena
out=$root/handoff_guard_diagnostic
mkdir -p "$out"
sha256sum "$binary" "$root/inputs/handoff_0.in" \
  "$root/inputs/handoff_16.in" > "$out/hashes.txt"
for sweeps in 0 16; do
  run=$out/post$sweeps
  mkdir -p "$run"
  cp "$root/inputs/handoff_${sweeps}.in" "$run/input.used"
  mpirun -outfile-pattern "$run/mpi-%r.log" -np 32 "$binary" \
    -i "$run/input.used" -d "$run" > "$run/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$run"/mpi-*.log || \
      ! grep -q 'cycle=1' "$run/mpi-0.log"; then exit 1; fi
  echo returncode=0 > "$run/status.txt"
done
