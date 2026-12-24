#!/bin/bash
set -euo pipefail
root=/sqfs/work/K2513/u6c645/wor229_20261210/pluto_hd_squid_20261225
cd "$root"
module purge >/dev/null 2>&1
module load BaseCPU/2025 >/dev/null 2>&1
export OMP_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
nodes=$(sort -u "$PBS_NODEFILE" | wc -l)
test "$nodes" = "${EXPECTED_NODES:?}"
ranks=$((64*nodes))
case "$nodes" in
  1) dec='4 4 4';;
  2) dec='4 4 8';;
  4) dec='4 8 8';;
  8) dec='8 8 8';;
  16) dec='8 8 16';;
  32) dec='8 16 16';;
  64) dec='16 16 16';;
  *) echo "unsupported node count: $nodes" >&2; exit 2;;
esac
read -r d1 d2 d3 <<< "$dec"
out="runs/cube_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$out"
cp "$PBS_NODEFILE" "$out/nodefile.txt"
module list > "$out/modules.txt" 2>&1
lscpu > "$out/lscpu.txt"
date -Is > "$out/start.txt"
printf 'nodes=%d ranks=%d ranks_per_node=64 threads=1 decomp=%d,%d,%d local_shape=64,64,64 warmup=1 timed=90\n' "$nodes" "$ranks" "$d1" "$d2" "$d3" > "$out/layout.txt"
for rep in 1 2; do
  run="$out/rep${rep}"
  mkdir -p "$run"
  cp "pluto_hllc_n${nodes}.ini" "$run/pluto.ini"
  sha256sum bins/pluto_hd "$run/pluto.ini" > "$run/hashes.sha256"
  cd "$run"
  date -Is > start.txt
  set +e
  /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
    mpirun -hostfile "$PBS_NODEFILE" -np "$ranks" -ppn 64 \
    "$root/bins/pluto_hd" -dec "$d1" "$d2" "$d3" -i pluto.ini -maxsteps 91 -no-write > stdout.log 2>&1
  rc=$?
  set -e
  echo "$rc" > exit_code.txt
  date -Is > end.txt
  if ((rc!=0)); then exit "$rc"; fi
  cd "$root"
done
date -Is > "$out/complete.txt"
