#!/bin/bash
# Short HD completion gate. Never launches the full trio on failure.
set -euo pipefail
root=/sqfs/work/K2513/u6c645/wor229_20261210
stage="$root/above64_20261229"
nodes=${WOR229_NODES:?}
case "$nodes" in
  65) bx=13; by=16; bz=20 ;;
  80) bx=16; by=16; bz=20 ;;
  96) bx=16; by=16; bz=24 ;;
  128) bx=16; by=16; bz=32 ;;
  *) echo "unsupported nodes=$nodes" >&2; exit 2 ;;
esac
ranks=$((64*nodes))
test "$((bx*by*bz))" -eq "$ranks"
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
job="$stage/probe_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$job"
cd "$job"
date -Ins > start.txt
cp "$PBS_NODEFILE" nodefile.txt
module list > modules.txt 2>&1
icpx --version > compiler.txt
mpiicpx -show > mpi_wrapper.txt
sha256sum "$root/athinput.weak64" "$root/bin/hd" > hashes.sha256
printf 'nodes=%s ranks=%s blocks=%sx%sx%s cells=%sx%sx%s\n' \
  "$nodes" "$ranks" "$bx" "$by" "$bz" \
  "$((64*bx))" "$((64*by))" "$((64*bz))" > layout.txt
set +e
timeout --signal=TERM --kill-after=10s 120s \
  mpirun -hostfile "$PBS_NODEFILE" -np "$ranks" -ppn 64 \
  "$root/bin/hd" -i "$root/athinput.weak64" \
  "mesh/nx1=$((64*bx))" "mesh/nx2=$((64*by))" "mesh/nx3=$((64*bz))" \
  "mesh/x1max=$bx" "mesh/x2max=$by" "mesh/x3max=$bz" \
  time/nlim=2 time/tlim=1.0e99 problem/dt=1.0e-4 \
  performance/enabled=true performance/warmup=1 \
  output1/dcycle=1000000 output2/dcycle=-1 \
  > stdout.log 2> stderr.log
status=$?
set -e
echo "$status" > exit_status.txt
date -Ins > end.txt
qstat -f "$PBS_JOBID" > qstat_end.txt 2>&1 || true
count=$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)
if (( status == 0 && count == ranks )) &&
   grep -q 'Terminating on cycle limit' stdout.log &&
   ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log; then
  echo PASS > complete.txt
else
  echo "FAIL status=$status rank_timers=$count expected=$ranks" > complete.txt
  exit 1
fi
