#!/bin/bash
# WOR-227: short 64^3 cells/rank, one-block/rank coupled MHD+FLD trial.
# Uses one active node of a two-node M-test-a allocation; separate from WOR-223.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor227_weak64_abba
set -euo pipefail

base=/work/mizutaniks/fld_postmerge_perf_20261206
root=/work/mizutaniks/wor227/weak64_tol_abba_20261210
job=$root/job_${SLURM_JOB_ID}
mkdir -p "$job"
binary=$base/bin/mhd_fld
input=$base/athinput.weak64
history_dcycle=${WOR227_HISTORY_DCYCLE:-1000000}
case "$history_dcycle" in 1|1000000) ;; *) exit 2;; esac
test -x "$binary"
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
module list > "$job/modules.txt" 2>&1
date -Is > "$job/start_time.txt"
scontrol show job -d "$SLURM_JOB_ID" > "$job/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$job/nodes.txt"
node=$(head -1 "$job/nodes.txt")
printf '%s\n' "$node" > "$job/active_node.txt"
sha256sum "$binary" "$input" "$base/src.sha256" > "$job/input_binary_source.sha256"
sha256sum "$0" > "$job/runner.sha256"
printf 'source_commit=54494e9ee31c8abf87e2a7b9429748516383dd5d\nsrc_tree=62db17d416cd7f2e733b134d95f939a7c33746cf\njob_id=%s\nactive_nodes=1\nallocated_nodes=2\nranks=112\ncells_per_rank=64^3\n' "$SLURM_JOB_ID" > "$job/manifest.txt"
printf 'history_dcycle=%s\n' "$history_dcycle" >> "$job/manifest.txt"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"

for arm in A1 B1 B2 A2; do
  run=$job/$arm
  mkdir -p "$run"
  if [[ $arm == A* ]]; then tol=1.0e-8; else tol=1.0e-6; fi
  args=(mesh/nx1=448 mesh/nx2=256 mesh/nx3=256
    mesh/x1max=7 mesh/x2max=4 mesh/x3max=4
    time/nlim=20 time/tlim=1.0e99 problem/dt=1.0e-4
    performance/enabled=true performance/warmup=1
    "output1/dcycle=$history_dcycle" output2/dcycle=-1
    "nrfld/fgmres_threshold=$tol")
  printf '%q ' "${args[@]}" > "$run/runtime.args"
  cd "$run"
  date -Is > start_time.txt
  squeue -h -w "$node" -o '%i %P %T %C %N' > coscheduled_before.txt
  srun --mpi=pmi2 --cpu-bind=cores -N1 -n112 --ntasks-per-node=112 -w "$node" \
    "$job/rank_wrapper.sh" "$binary" -i "$input" "${args[@]}" \
    > stdout.log 2> stderr.log
  date -Is > end_time.txt
  squeue -h -w "$node" -o '%i %P %T %C %N' > coscheduled_after.txt
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(grep -c '^\[NR\] status=converged' stdout.log)" -ge 20
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 112
  test "$(find . -maxdepth 1 -name 'resources_rank*.txt' | wc -l)" -eq 112
  sha256sum ./*.hst ./performance_rank*.json ./resources_rank*.txt > output.sha256
done
date -Is > "$job/end_time.txt"
printf 'PASS\n' > "$job/complete"
