#!/bin/bash
# Matched ideal-EOS MHD vs corrected MHD+FLD at one and eight ranks.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=flag_hoist_cost
#SBATCH --output=/work/mizutaniks/fld_flag_hoist_20261206/cost_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/fld_flag_hoist_20261206
fixed=/work/mizutaniks/fld_final_perf_20261206
job=$root/cost_${SLURM_JOB_ID}
mkdir -p "$job"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
srun --mpi=pmi2 -N 1 -n 8 hostname | sort | uniq -c > "$job/placement.txt"
sha256sum "$fixed/athinput.weak64" "$fixed/bin/mhd" \
  "$root/ideal_356988/build/bin/athena" > "$job/input_binary.sha256"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
for ranks in 1 8; do
  for rep in 0 1 2; do
    for variant in mhd corrected_fld; do
      run=$job/${variant}_p${ranks}_r${rep}
      mkdir -p "$run"
      cd "$run"
      if (( ranks == 1 )); then nx=64; xmax=1; else nx=128; xmax=2; fi
      if [[ $variant == mhd ]]; then binary=$fixed/bin/mhd; else binary=$root/ideal_356988/build/bin/athena; fi
      srun --mpi=pmi2 --cpu-bind=cores -N 1 -n "$ranks" \
        "$job/rank_wrapper.sh" "$binary" -i "$fixed/athinput.weak64" \
        mesh/nx1="$nx" mesh/nx2="$nx" mesh/nx3="$nx" \
        mesh/x1max="$xmax" mesh/x2max="$xmax" mesh/x3max="$xmax" \
        time/nlim=16 time/tlim=1.0e99 problem/dt=1.0e-4 \
        performance/enabled=true performance/warmup=1 \
        output1/dcycle=1000000 output2/dcycle=1000000 \
        > stdout.log 2> stderr.log
      grep -q 'Terminating on cycle limit' stdout.log
      ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
      test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks"
    done
  done
done
date -Ins > "$job/complete.txt"
