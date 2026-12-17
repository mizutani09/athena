#!/usr/bin/env bash
#SBATCH --job-name=w216_place_stab
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/placestab_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
binary=/work/mizutaniks/wor216_shifted_pulse_20261218/source/bin/athena
for position in face corner; do
  for repeat in 1 2 3; do
    dir="$root/placement_stability_runs/${position}_r${repeat}"
    mkdir -p "$dir"
    sed -e 's/nlim = 1000/nlim = 120/' -e 's/tlim = 0.003/tlim = 0.03/' -e 's/dcycle = 1000/dcycle = 8/' "$root/inputs/${position}_s64_moved.in" > "$dir/input.used"
    sha256sum "$dir/input.used" "$binary" > "$dir/hashes.txt"
    if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt mpirun -outfile-pattern 'mpi-%r.log' -np 64 "$binary" -i input.used -d . > run.log 2>&1 ); then rc=0; else rc=$?; fi
    echo returncode=$rc > "$dir/status.txt"
    echo "$position r$repeat rc=$rc last=$(grep '^cycle=' "$dir/mpi-0.log" | tail -1)"
  done
done
