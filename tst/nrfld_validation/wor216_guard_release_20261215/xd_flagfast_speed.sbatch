#!/usr/bin/env bash
#SBATCH --job-name=w216_flagfast_speed
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_jv_derivative_20261215/flagfast_speed_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_guard_jv_derivative_20261215
input=/work/mizutaniks/wor216_guard_integration_20261215/release_speed60/input.used
outroot=$root/flagfast_speed
mkdir -p "$outroot"
sha256sum "$input" "$root/source/bin/athena" \
  "$root/source_flagfast/bin/athena" > "$outroot/hashes.txt"
for rep in 1 2 3; do
  if [[ $rep == 2 ]]; then order='fast base'; else order='base fast'; fi
  for mode in $order; do
    out=$outroot/${mode}_${rep}
    mkdir -p "$out"
    if [[ $mode == base ]]; then binary=$root/source/bin/athena;
    else binary=$root/source_flagfast/bin/athena; fi
    env | grep -E '^(ATHENA_|OMP_|I_MPI_PIN)' | sort > "$out/environment.txt"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 112 "$binary" \
      -i "$input" -d "$out" > "$out/run.log" 2>&1
    if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
       ! grep -q 'cycle=60' "$out/mpi-0.log"; then exit 1; fi
    echo returncode=0 > "$out/status.txt"
  done
done
