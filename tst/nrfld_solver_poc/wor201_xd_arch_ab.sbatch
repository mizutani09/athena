#!/usr/bin/env bash
# Same-allocation comparison of pre-refactor native and new native/Lis backends.
# Stage the two immutable source snapshots and binaries in root before submission.
#SBATCH --job-name=wor201_arch_ab
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:20:00
#SBATCH --output=/work/mizutaniks/wor201-native-backend-20261203/arch_ab_%j.log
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

root=/work/mizutaniks/wor201-native-backend-20261203
test "$(git -C "$root/source" rev-parse HEAD)" = c7783033079bf519f76c845d6af973cf3a0a34ce
test "$(git -C "$root/source-arch" rev-parse HEAD)" = 765de0a9ef846205e820fa37e44059cdf280993b
sha256sum -c "$root/sample-build.sha256" "$root/sample-build-arch.sha256"
input="$root/source-arch/inputs/radiation/athinput.nrfld_lis_performance_ideal_64"
runroot="$root/runs/arch_ab_${SLURM_JOB_ID}"
mkdir -p "$runroot"
sha256sum "$input" "$root/sample-athena" "$root/sample-athena-arch" > "$runroot/manifest.sha256"

for rep in 1 2; do
  if (( rep == 1 )); then
    methods=(old_native arch_native arch_lis)
  else
    methods=(arch_lis arch_native old_native)
  fi
  for method in "${methods[@]}"; do
    case "$method" in
      old_native) binary="$root/sample-athena"; solver=fgmres;;
      arch_native) binary="$root/sample-athena-arch"; solver=fgmres;;
      arch_lis) binary="$root/sample-athena-arch"; solver=lis_user;;
    esac
    run="$runroot/${method}_r${rep}"
    mkdir -p "$run"
    export WOR199_RANK_TIME_DIR="$run"
    code=0
    srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 112 --ntasks-per-node=112 \
      bash -c 'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_RANK_TIME_DIR/rank_${SLURM_PROCID}.time" "$@"' \
      bash "$binary" -i "$input" -d "$run" \
      mesh/nx1=448 mesh/nx2=256 mesh/nx3=256 \
      mesh/x1max=7 mesh/x2max=4 mesh/x3max=4 \
      time/nlim=10 time/tlim=1.0e99 time/ncycle_out=10 \
      performance/warmup=1 output1/dcycle=1000000 output2/dcycle=1000000 \
      nrfld/fgmres_threshold=1e-8 nrfld/nr_threshold=1e-8 \
      nrfld/diagnostic_verbosity=0 nrfld/linear_solver="$solver" \
      > "$run/stdout.log" 2> "$run/stderr.log" || code=$?
    echo "$code" > "$run/status"
    if (( code != 0 )) || ! grep -q 'Terminating on cycle limit' "$run/stdout.log" \
       || grep -q 'FATAL ERROR\|accepted_relaxed' "$run/stdout.log" "$run/stderr.log" \
       || test "$(find "$run" -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -ne 112; then
      echo "FAIL $method rep=$rep code=$code" >&2
      exit 1
    fi
    echo "PASS $method rep=$rep"
  done
done
touch "$runroot/complete"
