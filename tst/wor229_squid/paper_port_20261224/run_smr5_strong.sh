#!/bin/bash
set -euo pipefail
cd "${PBS_O_WORKDIR:?}"
stage=$PWD
root=$(dirname "$stage")
nodes=${PORT_NODES:?}
ranks=$((64*nodes))
test "$(cat "$root/source.commit")" = 54494e9ee31c8abf87e2a7b9429748516383dd5d
test "$(sha256sum "$stage/athinput.smr5" | cut -d' ' -f1)" = 0df366eed9e7935e9a4aa24972e992de3013deccd6d341246c5976bcdc020bb3
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
job="$stage/smr5_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$job/run"
date -Ins > "$job/start.txt"
module list > "$job/modules.txt" 2>&1
cp "$PBS_NODEFILE" "$job/nodefile.txt"
icpx --version > "$job/compiler.txt"
mpiicpx -show > "$job/mpi_wrapper.txt"
sha256sum "$stage/athinput.smr5" "$stage/bin/smr5" > "$job/input_binary.sha256"
printf 'nodes=%s ranks=%s blocks=2752 active_cells=11272192\n' "$nodes" "$ranks" > "$job/layout.txt"
cd "$job/run"
date -Ins > start.txt
set +e
timeout --signal=TERM --kill-after=15s 1200s \
  mpirun -hostfile "${PBS_NODEFILE:?}" -np "$ranks" -ppn 64 \
  "$stage/rank_wrapper.sh" "$stage/bin/smr5" -i "$stage/athinput.smr5" \
  time/nlim=11 time/tlim=1.0e99 performance/enabled=true performance/warmup=1 \
  output1/dcycle=11 output2/dcycle=-1 \
  > stdout.log 2> stderr.log
status=$?
set -e
printf '%s\n' "$status" > exit_status.txt
date -Ins > end.txt
qstat -f "$PBS_JOBID" > qstat_end.txt 2>&1 || true
if ((status != 0)) || ! grep -q 'Terminating on cycle limit' stdout.log ||
   test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -ne "$ranks" ||
   test "$(find . -maxdepth 1 -name 'resources_*.txt' | wc -l)" -ne "$ranks" ||
   grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log; then
  printf 'FAIL status=%s\n' "$status" > "$job/complete.txt"
  exit 1
fi
python3 - "$ranks" <<'PY'
import json,sys
from pathlib import Path
n=int(sys.argv[1])
for i in range(n):
    d=json.loads(Path('performance_rank{}.json'.format(i)).read_text())
    assert d['warmup']==1 and len(d['steps'])==10
    assert all(s['newton_reason']=='converged' for s in d['steps'])
PY
sha256sum stdout.log performance_rank0.json *.hst > outputs.sha256
date -Ins > "$job/end.txt"
printf 'PASS\n' > "$job/complete.txt"
