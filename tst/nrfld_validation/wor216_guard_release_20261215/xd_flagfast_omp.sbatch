#!/usr/bin/env bash
# Final Jv and flag-cache binary, true two-thread OpenMP regression.
#SBATCH --job-name=w216_flagfast_omp
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_jv_derivative_20261215/flagfast_omp_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=2 OMP_PROC_BIND=close
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_guard_jv_derivative_20261215
cd "$root/source_flagfast_omp"
make clean
make -j16
out=$root/flagfast_omp2
mkdir -p "$out"
sed -E 's/^problem_id = .*/problem_id = w216_flagfast_omp2/; /<mesh>/a num_threads = 2' \
  /work/mizutaniks/wor216_guard_highorder_20261214/current_geom_static/input.used \
  > "$out/input.used"
sha256sum bin/athena "$out/input.used" > "$out/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 bin/athena \
  -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
  ! grep -q 'cycle=1' "$out/mpi-0.log"; then exit 1; fi
echo returncode=0 > "$out/status.txt"
