#!/usr/bin/env bash
#SBATCH --job-name=w216_mb32_exit
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_mb32_memory_20261218/exit_diag_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_mb32_memory_20261218
binary=/work/mizutaniks/wor216_shifted_pulse_20261218/source/bin/athena
for variant in off on; do
  dir="$root/exit_diagnosis/$variant"
  mkdir -p "$dir"
  cp "$root/inputs/oneblock_${variant}.in" "$dir/input.used"
  sha256sum "$binary" "$dir/input.used" > "$dir/hashes.txt"
  if ( cd "$dir" && mpirun -np 1 gdb --batch -ex 'set pagination off' -ex run -ex 'thread apply all bt 20' --args "$binary" -i input.used -d . > gdb.log 2>&1 ); then rc=0; else rc=$?; fi
  echo "returncode=$rc" > "$dir/status.txt"
  echo "$variant rc=$rc"
done
