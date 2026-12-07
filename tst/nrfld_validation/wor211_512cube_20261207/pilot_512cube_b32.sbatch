#!/bin/bash
# Full 512^3 resource-planning pilot: two 32^3 blocks per rank on 20 nodes.
# Four steps per case, with the first step excluded from timing. No field I/O.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=20
#SBATCH --ntasks=2048
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor211_pilot_b32
#SBATCH --output=/work/mizutaniks/wor211_512cube_20261207/pilot_b32_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor211_512cube_20261207
job=$root/b32_pilot_${SLURM_JOB_ID}
mkdir -p "$job"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
srun --mpi=pmi2 -n 2048 --ntasks-per-node=112 hostname \
  | sort | uniq -c > "$job/placement.txt"
sha256sum "$root/bin/wor211" "$root"/input.* \
  > "$job/input_binary.sha256"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
for case in pulse_static pulse_moving static_equilibrium; do
  run=$job/$case
  mkdir -p "$run"
  cd "$run"
  date -Ins > start.txt
  srun --mpi=pmi2 --cpu-bind=cores -n 2048 --ntasks-per-node=112 \
    "$job/rank_wrapper.sh" "$root/bin/wor211" -i "$root/input.$case" \
    meshblock/nx1=32 meshblock/nx2=32 meshblock/nx3=32 \
    time/nlim=4 time/tlim=1.0e99 time/ncycle_out=1000000 \
    performance/enabled=true performance/warmup=1 \
    output1/dcycle=1000000 output2/dt=0 output2/dcycle=-1 \
    output3/dt=0 output3/dcycle=-1 \
    > stdout.log 2> stderr.log
  date -Ins > end.txt
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" \
    -eq 2048
done
date -Ins > "$job/complete.txt"
