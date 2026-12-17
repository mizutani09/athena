#!/usr/bin/env bash
#SBATCH --job-name=w216_loop_fixed
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/loop_fixed_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
binary="$root/face_loop/source/bin/athena"
for repeat in 1 2 3; do
  case "$repeat" in
    1) variants=(center moved u128);;
    2) variants=(u128 center moved);;
    3) variants=(moved u128 center);;
  esac
  for variant in "${variants[@]}"; do
    dir="$root/face_loop_fixed_runs/${variant}_r${repeat}";mkdir -p "$dir"
    case "$variant" in
      center) cp "$root/fixed_central_runs/s64_r1/input.used" "$dir/input.used";;
      moved) cp "$root/fixed_hydro_comparison_runs/s64_r1/input.used" "$dir/input.used";;
      u128) cp "$root/fixed_hydro_timed_uniform_runs/u128_r1/input.used" "$dir/input.used";;
    esac
    sha256sum "$dir/input.used" "$binary" > "$dir/hashes.txt"
    if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt mpirun -outfile-pattern 'mpi-%r.log' -np 64 "$binary" -i input.used -d . > run.log 2>&1 ); then rc=0; else rc=$?; fi
    echo returncode=$rc > "$dir/status.txt"
    echo "$variant r$repeat rc=$rc $(cat "$dir/time.txt")"
  done
done
