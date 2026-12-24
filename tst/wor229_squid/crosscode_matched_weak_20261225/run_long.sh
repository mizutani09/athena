#!/bin/bash
set -euo pipefail
ulimit -c 0
base=/sqfs/work/K2513/u6c645/wor229_20261210
root="$base/crosscode_matched_weak_20261225"
cd "$root"
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
nodes=$(sort -u "$PBS_NODEFILE" | wc -l)
test "$nodes" = "${EXPECTED_NODES:?}"
ranks=$((64*nodes))
out="$root/runs/${SERIES:-long}_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$out"
cp "$PBS_NODEFILE" "$out/nodefile.txt"
module list > "$out/modules.txt" 2>&1
lscpu > "$out/lscpu.txt"
date -Is > "$out/start.txt"
printf 'nodes=%d ranks=%d ranks_per_node=64 warmup=1 timed=90\n' "$nodes" "$ranks" > "$out/layout.txt"
if [[ "$nodes" == 1 || "$nodes" == 8 || "$nodes" == 64 ]]; then
  order='athena ramses amrvac castro'
else
  order='athena amrvac castro'
fi
order="${CODES_ORDER:-$order}"
printf '%s\n' "$order" > "$out/order.txt"
for code in $order; do
  run="$out/$code"
  mkdir -p "$run/output"
  case "$code" in
    athena)
      bin="$base/paper_port_20261224/bin/hd_fld"
      cp "$base/paper_port_20261224/athinput.hd_fld_weak64" "$run/input"
      sed -i -e 's/nlim = 31/nlim = 91/' -e 's/^dcycle = 1000000$/dcycle = -1/' "$run/input"
      # Use the same geometry as the generated comparison inputs.
      case "$nodes" in
        1) geom='256 256 256 4 4 4';;
        2) geom='256 256 512 4 4 8';;
        4) geom='256 512 512 4 8 8';;
        8) geom='512 512 512 8 8 8';;
        16) geom='512 512 1024 8 8 16';;
        32) geom='512 1024 1024 8 16 16';;
        64) geom='1024 1024 1024 16 16 16';;
        *) exit 80;;
      esac
      read -r n1 n2 n3 b1 b2 b3 <<< "$geom"
      sed -i -e "0,/^nx1 = 64$/s//nx1 = $n1/" -e "0,/^nx2 = 64$/s//nx2 = $n2/" -e "0,/^nx3 = 64$/s//nx3 = $n3/" "$run/input"
      sed -i -e "s/^x1max = 1.0$/x1max = $b1.0/" -e "s/^x2max = 1.0$/x2max = $b2.0/" -e "s/^x3max = 1.0$/x3max = $b3.0/" "$run/input"
      export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
      ;;
    ramses)
      bin="$root/bins/ramses3d_lte"
      cp "generated/inputs/long_n$nodes/ramses/input.nml" "$run/input"
      if [[ -n "${RAMSES_STEPS_OVERRIDE:-}" ]]; then
        sed -i "s/nstepmax=91/nstepmax=$RAMSES_STEPS_OVERRIDE/" "$run/input"
      fi
      ;;
    amrvac) bin="$root/bins/amrvac_lte"; cp "generated/inputs/long_n$nodes/amrvac/input.par" "$run/input";;
    castro) bin="$root/bins/Castro3d_lte.gnu.MPI.ex"; cp "generated/inputs/long_n$nodes/castro/inputs" "$run/input";;
    *) exit 81;;
  esac
  cd "$run"
  sha256sum "$bin" input > hashes.sha256
  date -Is > start.txt
  rc=0
  if [[ "$code" == athena || "$code" == amrvac ]]; then
    /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
      mpirun -hostfile "$PBS_NODEFILE" -np "$ranks" -ppn 64 "$bin" -i input > stdout.log 2>&1 || rc=$?
  else
    /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
      mpirun -hostfile "$PBS_NODEFILE" -np "$ranks" -ppn 64 "$bin" input > stdout.log 2>&1 || rc=$?
  fi
  echo "$rc" > exit_code.txt
  date -Is > end.txt
  if ((rc!=0)); then exit "$rc"; fi
  cd "$root"
done
date -Is > "$out/complete.txt"
