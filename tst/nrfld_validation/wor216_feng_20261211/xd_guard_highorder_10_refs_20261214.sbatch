#!/usr/bin/env bash
# Same-binary uniform N64/N128 references for the 10x cube.
#SBATCH --job-name=w216_hi_10refs
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_highorder_20261214/refs10_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_GUARD_QUADRATIC_NORMAL ATHENA_WOR216_CUBIC_NORMAL || :
study=/work/mizutaniks/wor216_guard_highorder_20261214
binary=/work/mizutaniks/wor216_guard_speed_20261213/source_base/bin/athena
for n in 64 128; do
  root="$study/reference_10_uniform$n"
  mkdir -p "$root"
  base=/work/mizutaniks/wor216_guard_speed_20261213/inputs/sharp_cube10_uniform$n.in
  sed -E "s/^problem_id = .*/problem_id = wor216_reference_10_${n}/" "$base" > "$root/input.used"
  sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
  if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
    mpirun -outfile-pattern "$root/mpi-%r.log" -np 112 "$binary" \
    -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
    echo returncode=0 > "$root/status.txt"
  else
    rc=$?; echo "returncode=$rc" > "$root/status.txt"
  fi
done
