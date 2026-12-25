#!/bin/bash
# Within-allocation A/B/B/A comparison of PLUTO automatic and cubic rank layouts.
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
  *) exit 2;;
esac
read -r d1 d2 d3 <<< "$dec"
out="runs/pair_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$out"
cp "$PBS_NODEFILE" "$out/nodefile.txt"
module list > "$out/modules.txt" 2>&1
lscpu > "$out/lscpu.txt"
date -Is > "$out/start.txt"
printf 'nodes=%d ranks=%d ranks_per_node=64 threads=1 cubic_dec=%d,%d,%d order=auto,cube,cube,auto warmup=1 timed=90\n' "$nodes" "$ranks" "$d1" "$d2" "$d3" > "$out/layout.txt"
for slot in 1 2 3 4; do
  case "$slot" in 1|4) variant=auto;; 2|3) variant=cube;; esac
  run="$out/slot${slot}_${variant}"
  mkdir -p "$run"
  cp "pluto_hllc_n${nodes}.ini" "$run/pluto.ini"
  sha256sum bins/pluto_hd "$run/pluto.ini" > "$run/hashes.sha256"
  cd "$run"
  date -Is > start.txt
  set +e
  if [[ "$variant" == auto ]]; then
    /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
      mpirun -hostfile "$PBS_NODEFILE" -np "$ranks" -ppn 64 \
      "$root/bins/pluto_hd" -i pluto.ini -maxsteps 91 -no-write > stdout.log 2>&1
  else
    /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
      mpirun -hostfile "$PBS_NODEFILE" -np "$ranks" -ppn 64 \
      "$root/bins/pluto_hd" -dec "$d1" "$d2" "$d3" -i pluto.ini -maxsteps 91 -no-write > stdout.log 2>&1
  fi
  rc=$?
  set -e
  echo "$rc" > exit_code.txt
  date -Is > end.txt
  cd "$root"
  if ((rc != 0)); then exit "$rc"; fi
done
date -Is > "$out/complete.txt"
