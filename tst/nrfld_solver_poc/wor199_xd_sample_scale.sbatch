#!/usr/bin/env bash
# Paired native/Lis 64^3-cell-per-rank weak scaling. Submit with --nodes.
#SBATCH --job-name=wor199_sample_scale
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor199-lis-scale-20261202/sample_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_ENABLED=1
export ATHENA_PERFORMANCE_WARMUP=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
ulimit -c 0
root=/work/mizutaniks/wor199-lis-scale-20261202
binary="$root/sample-athena"
input="$root/source/inputs/radiation/athinput.nrfld_lis_performance_ideal_64"
test "$(git -C "$root/source" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
test -x "$binary"
sha256sum -c "$root/sample-build.sha256"
nodes=$SLURM_JOB_NUM_NODES
ranks=$((nodes*112))
fx=7; fy=4; fz=$((4*nodes))
nx1=$((64*fx)); nx2=$((64*fy)); nx3=$((64*fz))
cycles=${WOR199_CYCLES:-30}
reps=${WOR199_REPS:-3}
runroot="$root/runs/sample_${nodes}n_${SLURM_JOB_ID}"
mkdir -p "$runroot"
printf 'source=%s\nbinary=%s\ninput=%s\nnodes=%s\nranks=%s\ncycles=%s\nreps=%s\n' \
  "$WOR199_SOURCE_SHA" "$(sha256sum "$binary")" "$(sha256sum "$input")" \
  "$nodes" "$ranks" "$cycles" "$reps" > "$runroot/manifest.txt"
for rep in $(seq 1 "$reps"); do
  for solver in native lis; do
    run="$runroot/${solver}_r${rep}"
    mkdir -p "$run"
    cd "$run"
    args=(nrfld/linear_solver=fgmres)
    if [[ $solver == lis ]]; then
      # The source defaults these optional keys to FGMRES+MG. Athena++
      # command-line overrides require the key to exist in the input file.
      args=(nrfld/linear_solver=lis_user)
    fi
    export WOR199_RANK_TIME_DIR="$run"
    code=0
    srun --mpi=pmi2 --cpu-bind=cores -N "$nodes" -n "$ranks" \
      --ntasks-per-node=112 bash -c \
      'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_RANK_TIME_DIR/rank_${SLURM_PROCID}.time" "$@"' \
      bash "$binary" -i "$input" -d "$run" \
      mesh/nx1="$nx1" mesh/nx2="$nx2" mesh/nx3="$nx3" \
      mesh/x1max="$fx" mesh/x2max="$fy" mesh/x3max="$fz" \
      time/nlim="$cycles" time/tlim=1.0e99 time/ncycle_out="$cycles" \
      performance/warmup=1 output1/dcycle=1000000 output2/dcycle=1000000 \
      nrfld/fgmres_threshold=1e-8 nrfld/nr_threshold=1e-8 \
      nrfld/diagnostic_verbosity=0 "${args[@]}" \
      > stdout.log 2> stderr.log || code=$?
    printf '%s\n' "$code" > status
    if (( code != 0 )) || ! grep -q 'Terminating on cycle limit' stdout.log \
       || grep -q 'FATAL ERROR\|accepted_relaxed' stdout.log stderr.log \
       || test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -ne "$ranks"; then
      printf 'FAILED %s rep=%s code=%s\n' "$solver" "$rep" "$code" >&2
      exit 1
    fi
    printf 'PASS %s rep=%s ranks=%s\n' "$solver" "$rep" "$ranks"
  done
done
touch "$runroot/complete"
