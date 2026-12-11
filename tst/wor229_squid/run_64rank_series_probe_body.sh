#!/bin/bash
set -euo pipefail
cd "${PBS_O_WORKDIR:?}"
root=$PWD
source "$root/layout_64rank_series.sh"
nodes=${WOR229_NODES:?}
ranks=$((64 * nodes))
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
job="$root/series64_probe_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$job"
cd "$job"
date -Ins > start.txt
module list > modules.txt 2>&1
cp "$PBS_NODEFILE" nodefile.txt
sha256sum "$root/athinput.weak64" "$root/bin/hd" > input_binary.sha256
printf 'nodes=%s ranks=%s blocks=%sx%sx%s cells=%sx%sx%s\n' \
  "$nodes" "$ranks" "$bx" "$by" "$bz" "$((64*bx))" "$((64*by))" "$((64*bz))" > layout.txt
cat > rank_wrapper.sh <<'SH'
#!/bin/bash
set -euo pipefail
printf '%s\n' "$(hostname)" > "placement_${PMI_RANK:-unknown}.txt"
exec "$@"
SH
chmod +x rank_wrapper.sh
set +e
timeout --signal=TERM --kill-after=15s 180s \
  mpirun -hostfile "$PBS_NODEFILE" -np "$ranks" -ppn 64 \
  "$job/rank_wrapper.sh" "$root/bin/hd" \
  -i "$root/athinput.weak64" \
  "mesh/nx1=$((64*bx))" "mesh/nx2=$((64*by))" "mesh/nx3=$((64*bz))" \
  "mesh/x1max=$bx" "mesh/x2max=$by" "mesh/x3max=$bz" \
  time/nlim=2 time/tlim=1.0e99 problem/dt=1.0e-4 \
  performance/enabled=true performance/warmup=1 \
  output1/dcycle=1000000 output2/dcycle=-1 \
  > stdout.log 2> stderr.log
status=$?
set -e
printf '%s\n' "$status" > exit_status.txt
date -Ins > end.txt
qstat -f "$PBS_JOBID" > qstat_end.txt 2>&1 || true
if ((status == 0)) && grep -q 'Terminating on cycle limit' stdout.log &&
   test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks" &&
   test "$(find . -maxdepth 1 -name 'placement_*.txt' | wc -l)" -eq "$ranks"; then
  printf 'PASS\n' > complete.txt
else
  printf 'FAIL\n' > complete.txt
  exit 1
fi
