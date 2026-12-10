#!/bin/bash
# WOR-223 additional independent allocations; same binary/input/timing protocol.
# Submit with --nodes=max(2, active_nodes) --ntasks=112*allocation_nodes,
# followed by active_nodes, timed_steps, repeats. Each srun is independent.
# The 1-node case uses one active node in an exclusive two-node allocation.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:30:00
set -euo pipefail
nodes=${1:?active nodes required}
steps=${2:?timed steps required}
repeats=${3:?number of repeats required}
order=${4:?variant order required}
case "$nodes" in 1|50|104) ;; *) exit 2;; esac
case "$steps" in 90) ;; *) exit 2;; esac
test "$repeats" -ge 1
case "$order" in
  hmf) variants='hd mhd mhd_fld' ;;
  fhm) variants='mhd_fld hd mhd' ;;
  mfh) variants='mhd mhd_fld hd' ;;
  *) echo "unknown variant order: $order" >&2; exit 2 ;;
esac
ranks=$((112*nodes))
limit=$((steps+1))
base=/work/mizutaniks/fld_postmerge_perf_20261206
root=/work/mizutaniks/wor221_226_20261209/output
input=$base/athinput.weak64
if test "$nodes" -eq 104; then
  pilot=$root/wor223_104pilot_job359878
  full=$root/wor223_weak_90step_n104_359879
  test -s "$pilot/numerical_gate.txt"
  test -f "$pilot/complete.txt"
  test -f "$full/complete.txt"
  test "$(find "$full" -mindepth 2 -maxdepth 2 -name end.txt | wc -l)" -eq 30
fi
job=$root/wor223_weak_${steps}step_n${nodes}_${SLURM_JOB_ID}
mkdir "$job"
cp "$0" "$job/job_script.sbatch"
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
srun --mpi=pmi2 -N "$nodes" -n "$ranks" --ntasks-per-node=112 hostname \
  | sort | uniq -c > "$job/placement.txt"
sha256sum "$input" "$base/bin/hd" "$base/bin/mhd" "$base/bin/mhd_fld" \
  "$base/src.sha256" > "$job/input_binary_source.sha256"
printf 'active_nodes=%s\ntimed_steps=%s\nrepeats=%s\norder=%s\n' "$nodes" "$steps" "$repeats" "$order" > "$job/protocol.txt"
uname -a > "$job/kernel.txt"
lscpu > "$job/lscpu.txt"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
date -Ins > "$job/start.txt"
for variant in $variants; do
  for ((rep=0; rep<repeats; rep++)); do
    run=$job/${variant}_r${rep}
    mkdir -p "$run"
    cd "$run"
    date -Ins > start.txt
    srun --mpi=pmi2 --cpu-bind=cores -N "$nodes" -n "$ranks" \
      --ntasks-per-node=112 "$job/rank_wrapper.sh" "$base/bin/$variant" \
      -i "$input" \
      mesh/nx1=448 mesh/nx2=256 mesh/nx3=$((256*nodes)) \
      mesh/x1max=7 mesh/x2max=4 mesh/x3max=$((4*nodes)) \
      time/nlim="$limit" time/tlim=1.0e99 problem/dt=1.0e-4 \
      performance/enabled=true performance/warmup=1 \
      output1/dcycle=1000000 output2/dcycle=-1 \
      > stdout.log 2> stderr.log
    date -Ins > end.txt
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
    test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks"
  done
done
date -Ins > "$job/complete.txt"
