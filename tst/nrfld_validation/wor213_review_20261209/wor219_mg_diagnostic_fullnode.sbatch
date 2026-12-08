#!/bin/bash
# One active XD2000 node, matched A/B for instrumentation overhead.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor219_mg_diag
#SBATCH --output=/work/mizutaniks/wor213_mg_timing_20261209/fullnode_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor213_mg_timing_20261209
base=/work/mizutaniks/fld_postmerge_perf_20261206
job="$root/fullnode_${SLURM_JOB_ID}"
mkdir -p "$job"
case "${1:-baseline-first}" in
  baseline-first) order=(baseline instrumented) ;;
  instrumented-first) order=(instrumented baseline) ;;
  *) exit 2 ;;
esac
printf '%s\n' "${order[@]}" > "$job/order.txt"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
srun --mpi=pmi2 -N1 -n112 --ntasks-per-node=112 hostname \
  | sort | uniq -c > "$job/placement.txt"
sha256sum "$base/bin/mhd_fld" "$root/bin/mhd_fld_mgdiag" "$base/athinput.weak64" \
  > "$job/inputs.sha256"
for variant in "${order[@]}"; do
  run="$job/$variant"
  mkdir -p "$run"
  if [[ "$variant" == baseline ]]; then
    binary="$base/bin/mhd_fld"
    unset ATHENA_NRFLD_DIAGNOSTIC_MG_TIME || true
  else
    binary="$root/bin/mhd_fld_mgdiag"
    export ATHENA_NRFLD_DIAGNOSTIC_MG_TIME=1
  fi
  cd "$run"
  date -Ins > start.txt
  srun --mpi=pmi2 --cpu-bind=cores -N1 -n112 --ntasks-per-node=112 \
    "$binary" -i "$base/athinput.weak64" \
    mesh/nx1=448 mesh/nx2=256 mesh/nx3=256 \
    mesh/x1max=7 mesh/x2max=4 mesh/x3max=4 \
    time/nlim=16 time/tlim=1.0e99 problem/dt=1.0e-4 \
    performance/enabled=true performance/warmup=1 \
    output1/dcycle=1000000 output2/dcycle=-1 \
    > stdout.log 2> stderr.log
  date -Ins > end.txt
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 112
  if [[ "$variant" == instrumented ]]; then
    grep -q '\[LINEAR_FGMRES_MG_TIME\]' stdout.log
  fi
done
date -Ins > "$job/complete.txt"
