#!/usr/bin/env bash
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=10
#SBATCH --ntasks=1024
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor224_mz_512pilot10
#SBATCH --output=/work/mizutaniks/wor224_wenomz_release_20261210/jobs/pilot512_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor224_wenomz_release_20261210
job=$root/output/pilot512_${SLURM_JOB_ID}
mkdir -p "$job"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
sha256sum "$root/bin/wor224_mz" "$root"/inputs512/*.input > "$job/input_binary.sha256"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/usr/bin/env bash
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
for frame in static moving; do
  for method in plm wenomz; do
    label=pulse_${frame}_${method}
    run=$job/$label
    mkdir -p "$run"
    cd "$run"
    date -Ins > start.txt
    srun --mpi=pmi2 --cpu-bind=cores -n 1024 --ntasks-per-node=112 \
      "$job/rank_wrapper.sh" "$root/bin/wor224_mz" \
      -i "$root/inputs512/$label.input" time/nlim=4 time/tlim=1.0e99 \
      time/ncycle_out=1000000 performance/enabled=true performance/warmup=1 \
      output1/dcycle=1000000 output2/dt=0 output2/dcycle=-1 \
      output3/dt=0 output3/dcycle=-1 > stdout.log 2> stderr.log
    date -Ins > end.txt
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
  done
done
date -Ins > "$job/complete.txt"
