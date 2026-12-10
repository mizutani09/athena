#!/bin/bash
# Called by run_full76_n{1,2,4,8,16,32,64,128,256,512}.pbs.
set -euo pipefail
cd "${PBS_O_WORKDIR:?}"
root=$PWD
nodes=${WOR229_NODES:?}
case "$nodes" in
  1) by=2; bz=2 ;;
  2) by=4; bz=2 ;;
  4) by=4; bz=4 ;;
  8) by=8; bz=4 ;;
  16) by=8; bz=8 ;;
  32) by=16; bz=8 ;;
  64) by=16; bz=16 ;;
  128) by=32; bz=16 ;;
  256) by=32; bz=32 ;;
  512) by=64; bz=32 ;;
  *) echo "Unsupported node count: $nodes" >&2; exit 2 ;;
esac
ranks=$((76 * nodes))
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
job="$root/full76_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$job"
date -Ins > "$job/start.txt"
module list > "$job/modules.txt" 2>&1
cp "$PBS_NODEFILE" "$job/nodefile.txt"
icpx --version > "$job/compiler.txt"
mpiicpx -show > "$job/mpi_wrapper.txt"
sha256sum "$root/athinput.weak64" "$root"/bin/{hd,mhd,mhd_fld} > "$job/input_binary.sha256"
printf 'nodes=%s ranks=%s blocks=19x%sx%s cells=%sx%sx%s\n' \
  "$nodes" "$ranks" "$by" "$bz" 1216 "$((64 * by))" "$((64 * bz))" > "$job/layout.txt"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
{
  printf 'host=%s pid=%s PMI_RANK=%s\n' "$(hostname)" "$$" "${PMI_RANK:-unknown}"
  grep '^Cpus_allowed_list:' /proc/self/status
} > "placement_${PMI_RANK:-unknown}_$(hostname)_$$.txt"
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_${PMI_RANK:-unknown}_$(hostname)_$$.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
# One independent process per physics variant. Separate allocation repeats can follow the pilot.
for variant in hd mhd mhd_fld; do
  run="$job/$variant"
  mkdir -p "$run"
  cd "$run"
  date -Ins > start.txt
  mpirun -hostfile "${PBS_NODEFILE:?}" -np "$ranks" -ppn 76 \
    "$job/rank_wrapper.sh" "$root/bin/$variant" \
    -i "$root/athinput.weak64" \
    mesh/nx1=1216 "mesh/nx2=$((64 * by))" "mesh/nx3=$((64 * bz))" \
    mesh/x1max=19 "mesh/x2max=$by" "mesh/x3max=$bz" \
    time/nlim=91 time/tlim=1.0e99 problem/dt=1.0e-4 \
    performance/enabled=true performance/warmup=1 \
    output1/dcycle=1000000 output2/dcycle=-1 \
    > stdout.log 2> stderr.log
  date -Ins > end.txt
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks"
  test "$(find . -maxdepth 1 -name 'placement_*.txt' | wc -l)" -eq "$ranks"
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
  sha256sum stdout.log final_weak64.hst > outputs.sha256
done
date -Ins > "$job/end.txt"
printf 'PASS\n' > "$job/complete.txt"
