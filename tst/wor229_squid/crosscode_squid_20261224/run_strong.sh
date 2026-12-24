#!/bin/bash
set -euo pipefail
root=/sqfs/work/K2513/u6c645/wor229_20261210/crosscode_squid_20261224
cd "$root"
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
nodes=$(sort -u "${PBS_NODEFILE:?}" | wc -l)
ranks=$((64 * nodes))
trial=${TRIAL:-1}
out="$root/strong_runs/${PBS_JOBID:?}"
mkdir -p "$out"
printf 'nodes=%s ranks=%s ranks_per_node=64 trial=%s\n' "$nodes" "$ranks" "$trial" > "$out/layout.txt"
cp "$PBS_NODEFILE" "$out/nodefile.txt"
module list > "$out/modules.txt" 2>&1
lscpu > "$out/lscpu.txt"
date -Is > "$out/start.txt"
case "$((trial % 4))" in
  1) order='athena ramses amrvac castro';;
  2) order='castro amrvac ramses athena';;
  3) order='ramses athena castro amrvac';;
  0) order='amrvac castro athena ramses';;
esac
printf '%s\n' "$order" > "$out/order.txt"
for code in $order; do
  case "$code" in
    athena) bin="$root/bins/athena_wave"; input=input;;
    ramses) bin="$root/bins/ramses3d"; input=input.nml;;
    amrvac) bin="$root/bins/amrvac"; input=input.par;;
    castro) bin="$root/bins/Castro3d.gnu.MPI.ex"; input=inputs;;
  esac
  run="$out/$code"
  mkdir -p "$run/output"
  cp "$root/inputs/strong_n256/$code/$input" "$run/$input"
  if test -f "$root/inputs/strong_n256/$code/setup.json"; then
    cp "$root/inputs/strong_n256/$code/setup.json" "$run/setup.json"
  fi
  cd "$run"
  sha256sum "$bin" "$input" > source_input_binary.sha256
  date -Is > start.txt
  rc=0
  if [[ "$code" == athena || "$code" == amrvac ]]; then
    /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
      mpirun -hostfile "${PBS_NODEFILE:?}" -np "$ranks" -ppn 64 \
      "$bin" -i "$input" > stdout.log 2>&1 || rc=$?
  else
    /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
      mpirun -hostfile "${PBS_NODEFILE:?}" -np "$ranks" -ppn 64 \
      "$bin" "$input" > stdout.log 2>&1 || rc=$?
  fi
  case "$code" in
    athena) test -f eigenwave.prim.00001.athdf || rc=91;;
    ramses) test -f output_00002/info_00002.txt || rc=91;;
    amrvac) test -f output/eigenwave0001.dat || rc=91;;
    castro) test "$(find . -maxdepth 1 -type d -name 'plt_*' | wc -l)" -ge 2 || rc=91;;
  esac
  printf '%s\n' "$rc" > exit_code.txt
  date -Is > end.txt
  if (( rc != 0 )); then exit "$rc"; fi
  cd "$root"
done
date -Is > "$out/complete.txt"
