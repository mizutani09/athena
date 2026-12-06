#!/bin/bash
# Diagnostic A/B only: compare the historical ideal-gas smoother with the
# final pinned binary. This is separate from publication measurements.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=ideal_smoother_diag
#SBATCH --output=/work/mizutaniks/fld_final_perf_20261206/ideal_diagnosis_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/fld_final_perf_20261206
old=/work/mizutaniks/wor183/five_x_build_20261128_v1
input=$old/inputs/radiation/athinput.nrfld_performance_ideal_64
job=$root/ideal_diagnosis_${SLURM_JOB_ID}
mkdir -p "$job"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
hostname > "$job/node.txt"
sha256sum "$input" "$root/bin/mhd_fld" \
  "$old/athena_mhd_fld" "$root/source/src/pgen/nrfld_lis_performance_ideal.cpp" \
  "$old/src/pgen/nrfld_performance_ideal.cpp" > "$job/input_binary_pgen.sha256"
for rep in 0 1 2; do
  for case_name in final_jacobi old_jacobi old_inplace old_inplace_restart20; do
    run=$job/${case_name}_r${rep}
    mkdir -p "$run"
    cd "$run"
    binary=$root/bin/mhd_fld
    smoother=jacobi-rb
    restart=10
    if [[ "$case_name" == old_* ]]; then binary=$old/athena_mhd_fld; fi
    if [[ "$case_name" == old_inplace* ]]; then smoother=rb-inplace; fi
    if [[ "$case_name" == *_restart20 ]]; then restart=20; fi
    date -Ins > start.txt
    srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 1 \
      /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' -o resources.txt \
      "$binary" -i "$input" \
      time/nlim=16 time/tlim=1.0e99 time/ncycle_out=1000000 \
      problem/dt=1.0e-4 nrfld/smoother="$smoother" \
      nrfld/fgmres_restart="$restart" \
      nrfld/fgmres_mg_predictor_newton_iterations=0 \
      performance/enabled=true performance/warmup=1 \
      output1/dcycle=1000000 output2/dcycle=1000000 \
      > stdout.log 2> stderr.log
    date -Ins > end.txt
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
    test -f performance_rank0.json
  done
done
date -Ins > "$job/complete.txt"
