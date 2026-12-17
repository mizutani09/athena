#!/usr/bin/env bash
# Final candidate: normal GNU OpenMP build, implicit guarded post=0.
#SBATCH --job-name=w216_ready_omp
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=90G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/guard_ready_omp_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_multinode_20261216
src=$root/guard_ready_omp_source
outroot=$root/guard_ready_omp
mkdir -p "$outroot"
cd "$src"
make -j16
sha256sum bin/athena src/linear_solver/schur_linear_solver_driver.cpp \
  > "$outroot/source_binary.sha256"
template=$root/ready_omp_gcc/input.used
for threads in 1 2; do
  out=$outroot/threads$threads
  mkdir -p "$out"
  sed -e '/^post_schur_smooth = /d' \
    -e "s/^num_threads = .*/num_threads = $threads/" \
    "$template" > "$out/input.used"
  sha256sum "$out/input.used" > "$out/input.sha256"
  export OMP_NUM_THREADS=$threads OMP_PROC_BIND=close
  mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 "$src/bin/athena" \
    -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
     ! grep -q 'cycle=12' "$out/mpi-0.log" || \
     ! grep -q 'post_schur_smooth=0' "$out/mpi-0.log"; then exit 1; fi
  echo returncode=0 > "$out/status.txt"
done
