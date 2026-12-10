#!/bin/bash
# Called by run_weak_n{1,2,4}.pbs from the SQUID stage root.
set -euo pipefail
cd "${PBS_O_WORKDIR:?}"
root=$PWD
nodes=${WOR229_NODES:?}
case "$nodes" in 1|2|4) ;; *) exit 2 ;; esac
ranks=$((64 * nodes))
module purge >/dev/null 2>&1
module load BaseCPU/2025 hdf5/1.12.3.mpi >/dev/null 2>&1
export OMP_NUM_THREADS=1 I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
job="$root/weak_n${nodes}_${PBS_JOBID:?}"
mkdir -p "$job"
date -Ins > "$job/start.txt"
module list > "$job/modules.txt" 2>&1
cp "$PBS_NODEFILE" "$job/nodefile.txt"
qstat -f "$PBS_JOBID" > "$job/qstat.txt" || true
icpx --version > "$job/compiler.txt"
mpiicpx -show > "$job/mpi_wrapper.txt"
sha256sum "$root/athinput.weak64" "$root"/bin/{hd,mhd,mhd_fld} > "$job/input_binary.sha256"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
{
  printf 'host=%s pid=%s PMI_RANK=%s I_MPI_PIN_DOMAIN=%s\n' \
    "$(hostname)" "$$" "${PMI_RANK:-unknown}" "${I_MPI_PIN_DOMAIN:-unset}"
  grep '^Cpus_allowed_list:' /proc/self/status
} > "placement_$(hostname)_$$.txt"
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' -o "resources_$(hostname)_$$.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
for rep in 0 1 2 3 4; do
  if (( rep % 2 == 0 )); then
    order=(hd mhd mhd_fld)
  else
    order=(mhd_fld mhd hd)
  fi
  for variant in "${order[@]}"; do
    run="$job/${variant}_r${rep}"
    mkdir -p "$run"
    cd "$run"
    date -Ins > start.txt
mpirun -hostfile "${PBS_NODEFILE:?}" -np "$ranks" -ppn 64 \
      "$job/rank_wrapper.sh" "$root/bin/$variant" \
      -i "$root/athinput.weak64" \
      mesh/nx1=256 mesh/nx2=256 "mesh/nx3=$((256 * nodes))" \
      mesh/x1max=4 mesh/x2max=4 "mesh/x3max=$((4 * nodes))" \
      time/nlim=91 time/tlim=1.0e99 problem/dt=1.0e-4 \
      performance/enabled=true performance/warmup=1 \
      output1/dcycle=1000000 output2/dcycle=-1 \
      > stdout.log 2> stderr.log
    date -Ins > end.txt
    grep -q 'Terminating on cycle limit' stdout.log
    test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks"
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
    sha256sum stdout.log final_weak64.hst > outputs.sha256
  done
done
date -Ins > "$job/end.txt"
printf 'PASS\n' > "$job/complete.txt"
