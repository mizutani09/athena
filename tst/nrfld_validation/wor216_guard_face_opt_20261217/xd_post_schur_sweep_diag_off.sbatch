#!/usr/bin/env bash
# One-step true Schur residual for unguarded post-FGMRES sweeps 1/2/4/8.
#SBATCH --job-name=w216_post_off
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/post_sweep_diag_off_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
root=/work/mizutaniks/wor216_multinode_20261216
bin=$root/postdiag_source/bin/athena
outroot=$root/post_sweep_diag_off
mkdir -p "$outroot"
scontrol show job "$SLURM_JOB_ID" > "$outroot/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$outroot/slurm_nodes.txt"
sha256sum "$bin" > "$outroot/binary.sha256"
for sweeps in 1 2 4 8; do
  run=$outroot/post$sweeps
  mkdir -p "$run"
  sed -e "s/^post_schur_smooth = 0/post_schur_smooth = $sweeps/" \
      -e 's/^handoff_diagnostics = true/handoff_diagnostics = false/' \
      -e '/^handoff_diagnostics = false/a post_schur_true_residual_diag = true' \
      "$root/inputs/handoff_0.in" > "$run/input.used"
  sha256sum "$run/input.used" > "$run/input.sha256"
  mpirun -outfile-pattern "$run/mpi-%r.log" -np 32 "$bin" \
      -i "$run/input.used" -d "$run" > "$run/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$run"/mpi-*.log || \
      ! grep -q 'cycle=1' "$run/mpi-0.log"; then exit 1; fi
  grep '\[POST_SCHUR_TRUE\]' "$run/mpi-0.log" > "$run/summary.txt"
  echo returncode=0 > "$run/status.txt"
done
