#!/usr/bin/env bash
# One-node HD or MHD strong/weak scaling pilot on a fixed source and binary.
#SBATCH --job-name=wor199_scale_follow
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor199-followup-20261204/scaling_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1
ulimit -c 0
root=/work/mizutaniks/wor199-followup-20261204
variant=${WOR199_VARIANT:?Set WOR199_VARIANT to hd or mhd}
case "$variant" in hd|mhd) ;; *) echo "Invalid variant=$variant" >&2; exit 2;; esac
source_dir="$root/source-$variant"
binary="$root/$variant-athena"
input="$source_dir/inputs/radiation/athinput.nrfld_lis_performance_ideal_64"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
sha256sum -c "$root/$variant-build.sha256"
test -r "$input"
cycles=${WOR199_CYCLES:-8}
test "$cycles" -ge 4
runroot="$root/scaling_${variant}_${SLURM_JOB_ID}"
mkdir -p "$runroot"
printf 'source=%s\nbinary=%s\ninput=%s\njob=%s\npartition=%s\nvariant=%s\ncycles=%s\nwarmup=2\n' \
  "$WOR199_SOURCE_SHA" "$(sha256sum "$binary")" "$(sha256sum "$input")" \
  "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$variant" "$cycles" \
  > "$runroot/manifest.txt"
for scaling in strong weak; do
  for ranks in 8 16 32; do
    if [[ "$scaling" == strong ]]; then
      nx1=256; nx2=256; nx3=128; x1=4; x2=4; x3=2
    else
      case "$ranks" in
        8) nx1=128; nx2=128; nx3=128; x1=2; x2=2; x3=2;;
        16) nx1=256; nx2=128; nx3=128; x1=4; x2=2; x3=2;;
        32) nx1=256; nx2=256; nx3=128; x1=4; x2=4; x3=2;;
      esac
    fi
    for solver in native lis; do
      run="$runroot/${scaling}_${ranks}rank_${solver}"
      mkdir -p "$run"
      printf 'scaling=%s\nranks=%s\nmesh=%s,%s,%s\nextent=%s,%s,%s\nsolver=%s\n' \
        "$scaling" "$ranks" "$nx1" "$nx2" "$nx3" "$x1" "$x2" "$x3" \
        "$solver" > "$run/settings.txt"
      cd "$run"
      selected=fgmres
      if [[ "$solver" == lis ]]; then selected=lis_user; fi
      export WOR199_RANK_TIME_DIR="$run"
      code=0
      srun --mpi=pmi2 --cpu-bind=cores -N 1 -n "$ranks" \
        --ntasks-per-node="$ranks" bash -c \
        'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_RANK_TIME_DIR/rank_${SLURM_PROCID}.time" "$@"' \
        bash "$binary" -i "$input" -d "$run" \
        mesh/nx1="$nx1" mesh/nx2="$nx2" mesh/nx3="$nx3" \
        mesh/x1max="$x1" mesh/x2max="$x2" mesh/x3max="$x3" \
        time/nlim="$cycles" time/tlim=1.0e99 time/ncycle_out="$cycles" \
        performance/warmup=2 output1/dcycle=1000000 output2/dcycle=1000000 \
        nrfld/linear_solver="$selected" nrfld/diagnostic_verbosity=0 \
        > stdout.log 2> stderr.log || code=$?
      printf '%s\n' "$code" > status
      profiles=$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)
      if (( code != 0 )) || ! grep -q 'Terminating on cycle limit' stdout.log \
         || grep -q 'FATAL ERROR\|accepted_relaxed' stdout.log stderr.log \
         || (( profiles != ranks )); then
        printf 'FAILED %s %s %s ranks=%s code=%s profiles=%s\n' \
          "$variant" "$scaling" "$solver" "$ranks" "$code" "$profiles" >&2
        exit 1
      fi
      printf 'PASS %s %s %s ranks=%s\n' "$variant" "$scaling" "$solver" "$ranks"
    done
  done
done
touch "$runroot/complete"
