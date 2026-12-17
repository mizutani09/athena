#!/usr/bin/env bash
#SBATCH --job-name=w216_blockprof
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/blockprof_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
binary=/work/mizutaniks/wor216_shifted_pulse_20261218/source/bin/athena
for repeat in 1 2 3; do
  key=diagonal_s64_control_r${repeat}
  dir=$root/block_profile_runs/$key
  mkdir -p "$dir"
  cp $root/profile_inputs/diagonal_s64.in "$dir/input.used"
  sha256sum "$dir/input.used" "$binary" > "$dir/hashes.txt"
  if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt mpirun -outfile-pattern 'mpi-%r.log' -np 64 "$binary" -i input.used -d . > run.log 2>&1 ); then rc=0; else rc=$?; fi
  if (( rc != 0 )) || [[ $(find "$dir" -name '*.fields.*.athdf' | wc -l) -ne 2 ]] || [[ $(find "$dir" -name 'performance_rank*.json' | wc -l) -ne 64 ]] || grep -q 'FATAL ERROR' "$dir/mpi-0.log"; then echo "invalid returncode=$rc" > "$dir/status.txt"; else echo returncode=0 > "$dir/status.txt"; fi
  echo "$key $(cat "$dir/status.txt")"
done
