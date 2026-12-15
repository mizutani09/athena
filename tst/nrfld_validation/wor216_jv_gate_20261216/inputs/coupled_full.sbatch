#!/usr/bin/env bash
#SBATCH --job-name=w216_coupled_full
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=80G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_default_jv_20261216/coupled_full_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
root=/work/mizutaniks/wor216_default_jv_20261216
for mode in base jv face fast3; do
 out=$root/coupled_full/$mode
 mkdir -p "$out"
 cp "$root/inputs/coupled_full.in" "$out/input.used"
 sha256sum "$root/${mode}_source/bin/athena" "$out/input.used" > "$out/hashes.txt"
 /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 "$root/${mode}_source/bin/athena" -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
 if grep -q 'FATAL ERROR' "$out"/mpi-*.log || ! grep -q 'cycle=12' "$out/mpi-0.log"; then exit 1; fi
done
