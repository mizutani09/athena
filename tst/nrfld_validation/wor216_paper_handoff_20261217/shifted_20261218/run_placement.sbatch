#!/usr/bin/env bash
#SBATCH --job-name=w216_place
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/placement_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
binary=/work/mizutaniks/wor216_shifted_pulse_20261218/source/bin/athena
case "${GROUP:?GROUP required}" in
  face_coarse) positions=(face coarse);;
  diagonal_corner) positions=(diagonal corner);;
  *) echo "unknown GROUP=$GROUP" >&2; exit 2;;
esac
for pos in "${positions[@]}"; do
  for repeat in 1 2 3; do
    if (( repeat == 2 )); then grids=(s64 s32); modes=(moved control); else grids=(s32 s64); modes=(control moved); fi
    for grid in "${grids[@]}"; do
      for mode in "${modes[@]}"; do
        key="${pos}_${grid}_${mode}_r${repeat}"
        dir="$root/runs/$key"
        [[ -f "$dir/status.txt" ]] && continue
        mkdir -p "$dir"
        cp "$root/inputs/${pos}_${grid}_${mode}.in" "$dir/input.used"
        sha256sum "$dir/input.used" "$binary" > "$dir/hashes.txt"
        echo "begin $key $(date -u +%FT%TZ) $(hostname)"
        /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$dir/time.txt" \
          mpirun -outfile-pattern "$dir/mpi-%r.log" -np 64 \
          "$binary" -i "$dir/input.used" -d "$dir" > "$dir/run.log" 2>&1
        if grep -q 'FATAL ERROR' "$dir/mpi-0.log" ||
           [[ $(find "$dir" -name '*.fields.*.athdf' | wc -l) -ne 2 ]]; then
          echo invalid > "$dir/status.txt"; exit 2
        fi
        echo returncode=0 > "$dir/status.txt"
        echo "done $key $(date -u +%FT%TZ)"
      done
    done
  done
done
