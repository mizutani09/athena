#!/usr/bin/env bash
# Experimental actual Schur Jv residual before/after post smoothing.
#SBATCH --job-name=w216_post_true
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:12:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/post_true_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_multinode_20261216
src=$root/postdiag_source
outroot=$root/post_true_diag
mkdir -p "$outroot"
cd "$src"
make -j16
sha256sum bin/athena src/linear_solver/schur_linear_solver_driver.cpp \
  src/linear_solver/schur_linear_solver_driver.hpp > "$outroot/source_binary.sha256"
for guard in off on; do
  if [[ "$guard" == on ]]; then export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1;
  else unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :; fi
  export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
  for sweeps in 0 16; do
    run=$outroot/${guard}_post$sweeps
    mkdir -p "$run"
    sed -e 's/^handoff_diagnostics = true/handoff_diagnostics = false/' \
      -e '/^handoff_diagnostics = false/a post_schur_true_residual_diag = true' \
      "$root/inputs/handoff_${sweeps}.in" > "$run/input.used"
    sha256sum "$run/input.used" > "$run/input.sha256"
    set +e
    mpirun -outfile-pattern "$run/mpi-%r.log" -np 32 "$src/bin/athena" \
      -i "$run/input.used" -d "$run" > "$run/run.log" 2>&1
    rc=$?
    set -e
    echo "$rc" > "$run/exit_code.txt"
    grep -E '\[POST_SCHUR_TRUE\]|\[NR\] status=' "$run/mpi-0.log" \
      > "$run/summary.txt" || :
  done
done
