#!/bin/bash
# Compare final fields from independent WOR-202 publication restart arms on XD.
# Submit with WOR202_CASE and WOR202_RUN_JOB after the simulation job completes.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor202_h5diff
#SBATCH --output=/work/mizutaniks/wor202/adaptive_ab_20261204/wor202_h5diff_%j.log
set -euo pipefail

case_name=${WOR202_CASE:?}
run_job=${WOR202_RUN_JOB:?}
root=/work/mizutaniks/wor202/adaptive_ab_20261204/runs/${case_name}_${run_job}
test -f "$root/complete"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5

case "$case_name" in
  collapse) ids=(prim fld) ;;
  solar) ids=(prim_full uov_full) ;;
  *) echo "Invalid case: $case_name" >&2; exit 2 ;;
esac

for id in "${ids[@]}"; do
  base=("$root/base/out/"*."$id".*.athdf)
  test "${#base[@]}" -ge 2
  base_final=${base[-1]}
  for arm in adaptive_on adaptive_off; do
    other=("$root/$arm/out/"*."$id".*.athdf)
    test "${#other[@]}" -ge 2
    other_final=${other[-1]}
    printf 'COMPARE %s %s\nBASE %s\nOTHER %s\n' "$id" "$arm" "$base_final" "$other_final"
    h5dump -a Time "$base_final" | tail -n 5
    h5dump -a Time "$other_final" | tail -n 5
    if h5diff -q "$base_final" "$other_final"; then
      echo 'H5DIFF_EXACT_EQUAL'
    else
      echo 'H5DIFF_DIFFERENT'
      h5diff -q -d 1e-8 "$base_final" "$other_final" && echo 'H5DIFF_ABS_1E-8_EQUAL' || true
    fi
  done
done
