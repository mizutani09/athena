#!/bin/bash
set -euo pipefail
cd "${PBS_O_WORKDIR:?}"
stage=$PWD
root=$(dirname "$stage")
nodes=${PORT_NODES:?}
WOR229_NODES=$nodes
source "$root/layout_64rank_series.sh"
ranks=$((64*nodes))
test "$(cat "$root/source.commit")" = 54494e9ee31c8abf87e2a7b9429748516383dd5d
test "$(sha256sum "$stage/athinput.hd_fld_weak64" | cut -d' ' -f1)" = 617918c0d98619b3e63d632069ddabf99332fb63e001da52f9ad20ea77d9927f
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
job="$stage/hd_fld_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$job"
date -Ins > "$job/start.txt"
module list > "$job/modules.txt" 2>&1
cp "$PBS_NODEFILE" "$job/nodefile.txt"
icpx --version > "$job/compiler.txt"
mpiicpx -show > "$job/mpi_wrapper.txt"
sha256sum "$stage/athinput.hd_fld_weak64" "$stage/bin/hd_fld" > "$job/input_binary.sha256"
printf 'nodes=%s ranks=%s blocks=%sx%sx%s cells=%sx%sx%s\n' \
  "$nodes" "$ranks" "$bx" "$by" "$bz" "$((64*bx))" "$((64*by))" "$((64*bz))" > "$job/layout.txt"
run="$job/run"
mkdir "$run"
cd "$run"
date -Ins > start.txt
set +e
timeout --signal=TERM --kill-after=15s 600s \
  mpirun -hostfile "${PBS_NODEFILE:?}" -np "$ranks" -ppn 64 \
  "$stage/rank_wrapper.sh" "$stage/bin/hd_fld" \
  -i "$stage/athinput.hd_fld_weak64" \
  "mesh/nx1=$((64*bx))" "mesh/nx2=$((64*by))" "mesh/nx3=$((64*bz))" \
  "mesh/x1max=$bx" "mesh/x2max=$by" "mesh/x3max=$bz" \
  time/nlim=91 time/tlim=1.0e99 problem/dt=1.0e-4 \
  performance/enabled=true performance/warmup=1 \
  output1/dcycle=1000000 output2/dcycle=-1 \
  > stdout.log 2> stderr.log
status=$?
set -e
printf '%s\n' "$status" > exit_status.txt
date -Ins > end.txt
qstat -f "$PBS_JOBID" > qstat_end.txt 2>&1 || true
if ((status != 0)) || ! grep -q 'Terminating on cycle limit' stdout.log ||
   test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -ne "$ranks" ||
   test "$(find . -maxdepth 1 -name 'placement_*.txt' | wc -l)" -ne "$ranks" ||
   grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log; then
  printf 'FAIL status=%s\n' "$status" > "$job/complete.txt"
  exit 1
fi
python3 - "$ranks" <<'PY'
import json,sys
from pathlib import Path
n=int(sys.argv[1])
for i in range(n):
    d=json.loads(Path('performance_rank{}.json'.format(i)).read_text())
    assert d['warmup']==1 and len(d['steps'])==90
    assert all(s['newton_reason']=='converged' for s in d['steps'])
PY
sha256sum stdout.log performance_rank0.json final_weak64.hst > outputs.sha256
date -Ins > "$job/end.txt"
printf 'PASS\n' > "$job/complete.txt"
