#!/usr/bin/env bash
# State-face candidate: direct versus 4-step restart with normal MG default.
#SBATCH --job-name=w216_face_restart
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/guard_ready_restart_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_multinode_20261216
old=/work/mizutaniks/wor216_guard_highorder_20261214
binary=$root/guard_ready_source/bin/athena
for geometry in static adaptive; do
  out=$root/guard_ready_restart_$geometry
  mkdir -p "$out/direct" "$out/resumed"
  if [[ $geometry == static ]]; then
    base=/work/mizutaniks/wor216_guard_speed_20261213/inputs/sharp_cube10_smr64.in
    ranks=112
    sed -E '/^post_schur_smooth = /d; s/^problem_id = .*/problem_id = w216_face_restart_static/; s/^dcycle = 1000$/dcycle = 4/; s/^nlim = 1000$/nlim = 12/' "$base" > "$out/input.used"
  else
    base=$old/current_geom_adaptive/input.used
    ranks=32
    sed -E '/^post_schur_smooth = /d; s/^problem_id = .*/problem_id = w216_face_restart_adaptive/; s/^dcycle = 1$/dcycle = 4/; s/^nlim = 1$/nlim = 12/; s/^tlim = .*/tlim = 0.0000003000000000000000/' "$base" > "$out/input.used"
  fi
  sed -i '/<output2>/i <output3>\nfile_type = rst\ndcycle = 4\n' "$out/input.used"
  sha256sum "$binary" "$out/input.used" > "$out/hashes.txt"
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
  mpirun -outfile-pattern "$out/direct/mpi-%r.log" -np "$ranks" "$binary" \
    -i "$out/input.used" -d "$out/direct" > "$out/direct/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out/direct"/mpi-*.log || \
      ! grep -q 'cycle=12' "$out/direct/mpi-0.log"; then exit 1; fi
  echo returncode=0 > "$out/direct/status.txt"
  checkpoint=$(find "$out/direct" -maxdepth 1 -name '*.rst' | sort | head -1)
  echo "$checkpoint" > "$out/checkpoint.txt"
  mpirun -outfile-pattern "$out/resumed/mpi-%r.log" -np "$ranks" "$binary" \
    -r "$checkpoint" -d "$out/resumed" time/nlim=12 > "$out/resumed/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out/resumed"/mpi-*.log || \
      ! grep -q 'cycle=12' "$out/resumed/mpi-0.log"; then exit 1; fi
  echo returncode=0 > "$out/resumed/status.txt"
done
