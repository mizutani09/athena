#!/usr/bin/env bash
#SBATCH --job-name=w216_face16
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/face_loop16_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
source_dir="$root/face_loop/source"
cd "$source_dir"
make -j16 > "$root/face_loop/build.log" 2>&1
sha256sum src/nr_multigrid/NRFLD.cpp bin/athena Makefile > "$root/face_loop/build_hashes.txt"
for repeat in 1 2 3; do
  dir="$root/face_loop_block16_runs/diagonal_s64_control_r${repeat}"
  mkdir -p "$dir"
  cp "$root/block_profile_runs/diagonal_s64_control_r1/input.used" "$dir/input.used"
  sha256sum "$dir/input.used" "$source_dir/bin/athena" > "$dir/hashes.txt"
  if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt mpirun -outfile-pattern 'mpi-%r.log' -np 64 "$source_dir/bin/athena" -i input.used -d . > run.log 2>&1 ); then rc=0; else rc=$?; fi
  echo returncode=$rc > "$dir/status.txt"
  echo "r$repeat rc=$rc last=$(grep '^cycle=' "$dir/mpi-0.log" | tail -1)"
done
