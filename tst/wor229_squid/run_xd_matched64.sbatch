#!/bin/bash
# XD2000 same-workload reference: 64 ranks, 256^3 cells, fixed source/input.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor229_xd64
#SBATCH --output=/work/mizutaniks/wor229_matched64_20261210/xd64_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
src=/work/mizutaniks/fld_postmerge_perf_20261206
root=/work/mizutaniks/wor229_matched64_20261210
job="$root/xd64_${SLURM_JOB_ID:?}"
mkdir -p "$job"
date -Ins > "$job/start.txt"
module list > "$job/modules.txt" 2>&1
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
sha256sum "$src/athinput.weak64" "$src"/bin/{hd,mhd,mhd_fld} > "$job/input_binary.sha256"
test "$(sha256sum "$src/athinput.weak64" | cut -d' ' -f1)" = 36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012
srun --mpi=pmi2 -N 1 -n 64 --ntasks-per-node=64 hostname | sort | uniq -c > "$job/placement.txt"
for rep in 0 1 2; do
  if (( rep % 2 == 0 )); then order=(hd mhd mhd_fld); else order=(mhd_fld mhd hd); fi
  for variant in "${order[@]}"; do
    run="$job/${variant}_r${rep}"
    mkdir -p "$run"
    cd "$run"
    date -Ins > start.txt
    srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 64 --ntasks-per-node=64 \
      "$src/bin/$variant" -i "$src/athinput.weak64" \
      mesh/nx1=256 mesh/nx2=256 mesh/nx3=256 \
      mesh/x1max=4 mesh/x2max=4 mesh/x3max=4 \
      time/nlim=91 time/tlim=1.0e99 problem/dt=1.0e-4 \
      performance/enabled=true performance/warmup=1 \
      output1/dcycle=1000000 output2/dcycle=-1 \
      > stdout.log 2> stderr.log
    date -Ins > end.txt
    grep -q 'Terminating on cycle limit' stdout.log
    test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 64
  done
done
date -Ins > "$job/end.txt"
printf 'PASS\n' > "$job/complete.txt"
