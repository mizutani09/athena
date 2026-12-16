#!/usr/bin/env bash
#SBATCH --job-name=w216_jv_5pilot
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=560
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=2
#SBATCH --mem=110G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/pilot_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
root=/work/mizutaniks/wor216_multinode_20261216
bins=/work/mizutaniks/wor216_default_jv_20261216
mkdir -p "$root/pilot"
scontrol show job "$SLURM_JOB_ID" > "$root/pilot/slurm_job.txt"
for name in wide sharp; do
  out=$root/pilot/$name
  mkdir -p "$out"
  cp "$root/inputs/five_${name}_pilot.in" "$out/input.used"
  sha256sum "$out/input.used" "$bins/gate_source/bin/athena" > "$out/hashes.txt"
  env | grep -E '^(ATHENA_|OMP_|I_MPI_PIN)' | sort > "$out/environment.txt"
  /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
    mpirun -outfile-pattern "$out/mpi-%r.log" -np 560 \
      "$bins/gate_source/bin/athena" -i "$out/input.used" -d "$out" \
      > "$out/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out"/mpi-*.log || ! grep -q 'cycle=1' "$out/mpi-0.log"; then
    exit 1
  fi
  echo returncode=0 > "$out/status.txt"
done
