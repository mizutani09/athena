#!/usr/bin/env bash
#SBATCH --job-name=w216_fixed_center
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/fixed_center_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
binary=/work/mizutaniks/wor216_shifted_pulse_20261218/source/bin/athena
for repeat in 1 2 3; do
  dir="$root/fixed_central_runs/s64_r${repeat}";mkdir -p "$dir"
  sed -e '/^<hydro>$/a active = fixed' -e 's/nlim = 1000/nlim = 120/' "$root/block_profile_runs/diagonal_s64_control_r1/input.used" > "$dir/input.used"
  sha256sum "$dir/input.used" "$binary" > "$dir/hashes.txt"
  if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt mpirun -outfile-pattern 'mpi-%r.log' -np 64 "$binary" -i input.used -d . > run.log 2>&1 ); then rc=0; else rc=$?; fi
  echo returncode=$rc > "$dir/status.txt"
  echo "center r$repeat rc=$rc $(cat "$dir/time.txt")"
done
