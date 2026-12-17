#!/usr/bin/env bash
#SBATCH --job-name=w216_coeff
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/coeff_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
binary=/work/mizutaniks/wor216_shifted_pulse_20261218/source/bin/athena
base="$root/profile_inputs/placement_diagonal_s64_moved.in"
for variant in flatD_corner flatD_max grad025; do
  dir="$root/coefficient_runs/$variant";mkdir -p "$dir"
  case "$variant" in
    flatD_corner) sed -e 's/const_opacity = 4.0/const_opacity = 2.955/' -e 's/sinusoidal_diffusion_amplitude = 0.5/sinusoidal_diffusion_amplitude = 0.0/' "$base" > "$dir/input.used";;
    flatD_max) sed -e 's/const_opacity = 4.0/const_opacity = 2.666666666666667/' -e 's/sinusoidal_diffusion_amplitude = 0.5/sinusoidal_diffusion_amplitude = 0.0/' "$base" > "$dir/input.used";;
    grad025) sed -e 's/sinusoidal_diffusion_amplitude = 0.5/sinusoidal_diffusion_amplitude = 0.25/' "$base" > "$dir/input.used";;
  esac
  sha256sum "$dir/input.used" "$binary" > "$dir/hashes.txt"
  if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt mpirun -outfile-pattern 'mpi-%r.log' -np 64 "$binary" -i input.used -d . > run.log 2>&1 ); then rc=0; else rc=$?; fi
  echo returncode=$rc > "$dir/status.txt"
  echo "$variant rc=$rc last=$(grep '^cycle=' "$dir/mpi-0.log" | tail -1)"
done
