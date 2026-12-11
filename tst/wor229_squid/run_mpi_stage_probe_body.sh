#!/bin/bash
set -euo pipefail
cd "${PBS_O_WORKDIR:?}"
root=$PWD
nodes=${WOR229_NODES:?}
case "$nodes" in 64|128) ;; *) exit 2 ;; esac
module purge >/dev/null 2>&1
module load BaseCPU/2025 >/dev/null 2>&1
export OMP_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
if [[ ${WOR229_ADJUST_ALLREDUCE:-0} == 1 ]]; then
  export I_MPI_ADJUST_ALLREDUCE=1
  adjust=1
else
  unset I_MPI_ADJUST_ALLREDUCE
  adjust=unset
fi
job="$root/mpi_stage_probe_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$job"
cd "$job"
date -Ins > start.txt
module list > modules.txt 2>&1
cp "$PBS_NODEFILE" nodefile.txt
mpiicpx -O2 "$root/mpi_stage_probe.cpp" -o mpi_stage_probe
mpiicpx -show > mpi_wrapper.txt
sha256sum "$root/mpi_stage_probe.cpp" mpi_stage_probe > source_binary.sha256
printf 'nodes=%s ranks=%s ppn=76 I_MPI_ADJUST_ALLREDUCE=%s\n' "$nodes" "$((76*nodes))" "$adjust" > layout.txt
set +e
timeout --signal=TERM --kill-after=15s 180s \
  mpirun -hostfile "$PBS_NODEFILE" -np "$((76*nodes))" -ppn 76 ./mpi_stage_probe \
  > stdout.log 2> stderr.log
status=$?
set -e
printf '%s\n' "$status" > exit_status.txt
date -Ins > end.txt
qstat -f "$PBS_JOBID" > qstat_end.txt 2>&1 || true
if ((status == 0)) && grep -q '^stage=after_finalize status=0$' stdout.log; then
  printf 'PASS\n' > complete.txt
else
  printf 'FAIL\n' > complete.txt
  exit 1
fi
