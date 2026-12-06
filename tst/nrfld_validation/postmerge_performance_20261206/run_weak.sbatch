#!/bin/bash
# Submit as: sbatch --nodes=2|5|10|20 --ntasks=224|560|1120|2240 \
#                 --job-name=postmerge_weak_N --output=.../weak_N_%j.out run_weak.sbatch N
# One-node data use one active node in a two-node exclusive M-test-a allocation.
# HDF5 output is disabled in all weak windows; an output-enabled pilot checks fields.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:30:00

set -euo pipefail
nodes=${1:?active node count required}
case "$nodes" in 1|5|10|20) ;; *) exit 2;; esac
ranks=$((112*nodes))
root=/work/mizutaniks/fld_postmerge_perf_20261206
input=$root/athinput.weak64
job=$root/weak_n${nodes}_${SLURM_JOB_ID}
mkdir -p "$job"
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
srun --mpi=pmi2 -N "$nodes" -n "$ranks" --ntasks-per-node=112 hostname \
  | sort | uniq -c > "$job/placement.txt"
sha256sum "$input" "$root/bin/hd" "$root/bin/mhd" "$root/bin/mhd_fld" \
  > "$job/input_binary.sha256"
date -Ins > "$job/start.txt"

cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"

for variant in hd mhd mhd_fld; do
  for rep in 0 1 2; do
    run=$job/${variant}_r${rep}
    mkdir -p "$run"
    cd "$run"
    date -Ins > start.txt
    srun --mpi=pmi2 --cpu-bind=cores -N "$nodes" -n "$ranks" \
      --ntasks-per-node=112 "$job/rank_wrapper.sh" "$root/bin/$variant" \
      -i "$input" \
      mesh/nx1=448 mesh/nx2=256 mesh/nx3=$((256*nodes)) \
      mesh/x1max=7 mesh/x2max=4 mesh/x3max=$((4*nodes)) \
      time/nlim=31 time/tlim=1.0e99 problem/dt=1.0e-4 \
      performance/enabled=true performance/warmup=1 \
      output1/dcycle=1000000 output2/dcycle=-1 \
      > stdout.log 2> stderr.log
    date -Ins > end.txt
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
    test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks"
  done
done
date -Ins > "$job/complete.txt"
