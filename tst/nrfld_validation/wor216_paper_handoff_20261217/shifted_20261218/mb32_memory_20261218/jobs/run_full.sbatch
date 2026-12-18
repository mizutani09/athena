#!/usr/bin/env bash
#SBATCH --job-name=w216_mb32_memory
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_mb32_memory_20261218/full_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_mb32_memory_20261218
binary=/work/mizutaniks/wor216_shifted_pulse_20261218/source/bin/athena
for variant in u128 s128_256 u256; do
  dir="$root/full_runs/$variant"
  mkdir -p "$dir"
  cp "$root/inputs/${variant}_full.in" "$dir/input.used"
  sha256sum "$binary" "$dir/input.used" > "$dir/hashes.txt"
  if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt mpirun -outfile-pattern 'mpi-%r.log' -np 64 "$binary" -i input.used -d . > run.log 2>&1 ); then rc=0; else rc=$?; fi
  echo "returncode=$rc" > "$dir/status.txt"
  echo "$variant rc=$rc $(cat "$dir/time.txt")"
done
