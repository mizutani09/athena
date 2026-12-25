#!/bin/bash
set -euo pipefail
root=/sqfs/work/K2513/u6c645/wor229_20261210/hd_fld_ratio_20261225
base=/sqfs/work/K2513/u6c645/wor229_20261210/crosscode_matched_weak_20261225
cd "$root"
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
test "$(sort -u "$PBS_NODEFILE" | wc -l)" = 1
code="${RATIO_CODE:?}"
case "$code" in
  ramses) binary='' ;;
  ramses_mhd) binary='' ;;
  castro) binary='' ;;
  amrvac) binary='' ;;
  athena) binary='' ;;
  *) echo "unsupported code $code" >&2; exit 2;;
esac
out="$root/runs/${code}_${PBS_JOBID:?}"
mkdir -p "$out"
cp "$PBS_NODEFILE" "$out/nodefile.txt"
module list > "$out/modules.txt" 2>&1
date -Is > "$out/start.txt"
printf 'code=%s ranks=64 ranks_per_node=64 order=HD,FLD,FLD,HD total_steps=11 timed_steps=10\n' "$code" > "$out/layout.txt"
for slot in 1 2 3 4; do
  case "$slot" in 1|4) mode=hd;; 2|3) mode=fld;; esac
  if [[ "$code" == amrvac ]]; then
    if [[ "$mode" == hd ]]; then binary="$root/bins/amrvac_hd"; else binary="$base/bins/amrvac_lte"; fi
  elif [[ "$code" == ramses ]]; then
    if [[ "$mode" == hd ]]; then binary="$root/bins/ramses3d_hd"; else binary="$root/bins/ramses3d_hdfld"; fi
  elif [[ "$code" == ramses_mhd ]]; then
    binary="$base/bins/ramses3d_lte"
  elif [[ "$code" == castro ]]; then
    if [[ "$mode" == hd ]]; then binary="$root/bins/castro3d_hd.gnu.MPI.ex"; else binary="$base/bins/Castro3d_lte.gnu.MPI.ex"; fi
  elif [[ "$code" == athena ]]; then
    if [[ "$mode" == hd ]]; then binary=/sqfs/work/K2513/u6c645/wor229_20261210/bin/hd; else binary=/sqfs/work/K2513/u6c645/wor229_20261210/paper_port_20261224/bin/hd_fld; fi
  fi
  run="$out/slot${slot}_${mode}"
  mkdir -p "$run"
  input_code="$code"
  if [[ "$code" == ramses_mhd ]]; then input_code=ramses; fi
  cp "inputs/${input_code}_${mode}.input" "$run/input"
  sha256sum "$binary" "$run/input" > "$run/hashes.sha256"
  cd "$run"
  if [[ "$code" == amrvac ]]; then mkdir -p output; fi
  date -Is > start.txt
  set +e
  if [[ "$code" == athena ]]; then export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1; fi
  if [[ "$code" == amrvac || "$code" == athena ]]; then
    /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
      timeout 600s mpirun -hostfile "$PBS_NODEFILE" -np 64 -ppn 64 "$binary" -i input > stdout.log 2>&1
  else
    /usr/bin/time -f 'wall_s=%e launcher_maxrss_kb=%M' -o time.txt \
      timeout 600s mpirun -hostfile "$PBS_NODEFILE" -np 64 -ppn 64 "$binary" input > stdout.log 2>&1
  fi
  rc=$?
  if [[ "$code" == amrvac ]] && grep -Eq 'ERROR for processor|application called MPI_Abort|forrtl: severe' stdout.log; then rc=1; fi
  set -e
  echo "$rc" > exit_code.txt
  date -Is > end.txt
  cd "$root"
  if ((rc!=0)); then exit "$rc"; fi
done
date -Is > "$out/complete.txt"
