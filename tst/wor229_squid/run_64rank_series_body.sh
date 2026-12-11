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
job="$root/series64_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$job"
date -Ins > "$job/start.txt"
module list > "$job/modules.txt" 2>&1
cp "$PBS_NODEFILE" "$job/nodefile.txt"
icpx --version > "$job/compiler.txt"
mpiicpx -show > "$job/mpi_wrapper.txt"
sha256sum "$root/athinput.weak64" "$root"/bin/{hd,mhd,mhd_fld} > "$job/input_binary.sha256"
printf 'nodes=%s ranks=%s blocks=%sx%sx%s cells=%sx%sx%s\n' \
  "$nodes" "$ranks" "$bx" "$by" "$bz" "$((64*bx))" "$((64*by))" "$((64*bz))" > "$job/layout.txt"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
{
  printf 'host=%s rank=%s\n' "$(hostname)" "${PMI_RANK:-unknown}"
  grep '^Cpus_allowed_list:' /proc/self/status
} > "placement_${PMI_RANK:-unknown}.txt"
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_${PMI_RANK:-unknown}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
for variant in hd mhd mhd_fld; do
  run="$job/$variant"
  mkdir -p "$run"
  cd "$run"
  date -Ins > start.txt
  case "$variant" in
    hd) cap=240 ;;
    mhd) cap=360 ;;
    mhd_fld) cap=2400 ;;
  esac
  set +e
  timeout --signal=TERM --kill-after=15s "${cap}s" \
    mpirun -hostfile "${PBS_NODEFILE:?}" -np "$ranks" -ppn 64 \
    "$job/rank_wrapper.sh" "$root/bin/$variant" \
    -i "$root/athinput.weak64" \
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
    printf 'FAIL variant=%s status=%s\n' "$variant" "$status" > "$job/complete.txt"
    exit 1
  fi
  sha256sum stdout.log final_weak64.hst > outputs.sha256
done
date -Ins > "$job/end.txt"
printf 'PASS\n' > "$job/complete.txt"
