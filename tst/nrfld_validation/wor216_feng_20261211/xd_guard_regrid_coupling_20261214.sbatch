#!/usr/bin/env bash
# Experimental guard validation: dynamic mesh change and gas-radiation coupling.
#SBATCH --job-name=w216_guard_dyn
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_guard_highorder_20261214/dyn_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_COARSE_TANGENT=1 ATHENA_WOR216_QUADRATIC_NORMAL=1
export ATHENA_WOR216_GUARD_QUADRATIC_NORMAL=1
study=/work/mizutaniks/wor216_guard_highorder_20261214
binary=/work/mizutaniks/wor216_guard_speed_20261213/source_base/bin/athena
base=/work/mizutaniks/wor216_guard_speed_20261213/inputs/sharp_cube10_smr64.in
for geometry in static adaptive; do
  for physics in radiation coupled; do
    root="$study/dyn_${geometry}_${physics}"
    mkdir -p "$root"
    cp "$base" "$root/input.used"
    sed -i -E "s/^problem_id = .*/problem_id = w216_${geometry}_${physics}/; s/^dcycle = 1000$/dcycle = 1/" "$root/input.used"
    if [[ $geometry == adaptive ]]; then
      sed -i 's/refinement = static/refinement = adaptive/; /<meshblock>/i numlevel = 2\nderefine_count = 1\n' "$root/input.used"
      sed -i '/<problem>/a test_regrid_cycle = 5\ntest_refine_cuboid = true\nrefine_x2min = 0.25\nrefine_x2max = 0.75\nrefine_x3min = 0.25\nrefine_x3max = 0.75' "$root/input.used"
      sed -i '/<refinement1>/,/<hydro>/{ /<hydro>/!d; }' "$root/input.used"
      sed -i 's/^nlim = 1000$/nlim = 12/' "$root/input.used"
    fi
    if [[ $physics == coupled ]]; then
      sed -i 's/^is_couple = false$/is_couple = true/; s/^only_rad = true$/only_rad = false/' "$root/input.used"
    fi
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
done
