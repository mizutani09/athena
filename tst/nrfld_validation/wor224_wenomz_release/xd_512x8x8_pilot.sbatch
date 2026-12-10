#!/usr/bin/env bash
# One-node 100-cycle resource and speed pilot for the 512x8x8 pulse.
# The M-debug queue limits total wall time to 15 minutes.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor224_pulse_512x8_pilot
#SBATCH --output=/work/mizutaniks/wor224_wenomz_release_20261210/jobs/pilot512x8_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor224_wenomz_release_20261210
run=$root/pilot512x8x8/job_${SLURM_JOB_ID}
mkdir -p "$run"
cd "$run"
module list 2> modules.log
scontrol show job "$SLURM_JOB_ID" > slurm_job.txt
sha256sum "$root/bin/wor224_mz" "$root/inputs512x8x8/static_wenomz.input" > input_binary.sha256
cat > rank_wrapper.sh <<'SH'
#!/usr/bin/env bash
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x rank_wrapper.sh
srun --mpi=pmi2 --cpu-bind=cores -n 64 --ntasks-per-node=64 \
  "$run/rank_wrapper.sh" "$root/bin/wor224_mz" \
  -i "$root/inputs512x8x8/static_wenomz.input" \
  time/nlim=100 time/tlim=1.0e99 time/ncycle_out=1000000 \
  output1/dcycle=1000000 output2/dt=0 output2/dcycle=-1 \
  output3/dt=0 output3/dcycle=-1 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
date -Ins > complete.txt
