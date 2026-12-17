#!/usr/bin/env bash
#SBATCH --job-name=w216_sin_gauss
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_sinusoidal_pulse_20261217/job_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_QUADRATIC_NORMAL || :
root=/work/mizutaniks/wor216_sinusoidal_pulse_20261217
case_name="${CASE:?set CASE}"
dir="$root/runs/$case_name"
mkdir -p "$dir"
cp "$root/inputs/$case_name.in" "$dir/input.used"
sha256sum "$dir/input.used" "$root/source/bin/athena" > "$dir/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$dir/environment.txt"
/usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$dir/time.txt" mpirun -outfile-pattern "$dir/mpi-%r.log" -np 64 "$root/source/bin/athena" -i "$dir/input.used" -d "$dir" > "$dir/run.log" 2>&1
if grep -q 'FATAL ERROR' "$dir/mpi-0.log" || [[ $(find "$dir" -name '*.fields.*.athdf' | wc -l) -ne 2 ]]; then echo 'invalid_physics_run=1' > "$dir/status.txt"; exit 2; fi
printf 'returncode=0' > "$dir/status.txt"
