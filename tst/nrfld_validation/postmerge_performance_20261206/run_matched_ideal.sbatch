#!/bin/bash
# Final-source ideal-EOS control. The historical WOR-201 table-EOS PGen is absent.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:30:00
#SBATCH --job-name=fld_postmerge_matched
#SBATCH --output=/work/mizutaniks/fld_postmerge_perf_20261206/matched_ideal_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/fld_postmerge_perf_20261206
job=$root/matched_ideal_${SLURM_JOB_ID}
input=$root/athinput.weak64
mkdir -p "$job"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
sha256sum "$input" "$root/bin/mhd" "$root/bin/mhd_fld" > "$job/input_binary.sha256"
srun --mpi=pmi2 -N 1 -n 8 hostname | sort | uniq -c > "$job/placement.txt"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
for ranks in 1 8; do
  for rep in 0 1 2; do
    for variant in mhd mhd_fld; do
      run=$job/${variant}_p${ranks}_r${rep}
      mkdir -p "$run"
      cd "$run"
      date -Ins > start.txt
      if (( ranks == 1 )); then
        nx=64; xmax=1
      else
        nx=128; xmax=2
      fi
      srun --mpi=pmi2 --cpu-bind=cores -N 1 -n "$ranks" \
        "$job/rank_wrapper.sh" "$root/bin/$variant" -i "$input" \
        mesh/nx1="$nx" mesh/nx2="$nx" mesh/nx3="$nx" \
        mesh/x1max="$xmax" mesh/x2max="$xmax" mesh/x3max="$xmax" \
        time/nlim=16 time/tlim=1.0e99 problem/dt=1.0e-4 \
        performance/enabled=true performance/warmup=1 \
        output1/dcycle=1000000 output2/dcycle=1000000 \
        > stdout.log 2> stderr.log
      date -Ins > end.txt
      grep -q 'Terminating on cycle limit' stdout.log
      ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
      test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks"
    done
  done
done
date -Ins > "$job/complete.txt"
