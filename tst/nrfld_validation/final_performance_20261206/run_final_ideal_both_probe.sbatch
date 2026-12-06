#!/bin/bash
# Profile a disposable legacy-mode build with the centered-face and series-resistance flags forced
# to its already-false value. Never use this binary in the paper results.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=ideal_both_probe
#SBATCH --output=/work/mizutaniks/fld_final_perf_20261206/ideal_both_%j.out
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
job=$root/ideal_both_${SLURM_JOB_ID}
mkdir -p "$job/build" "$job/run"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
hostname > "$job/node.txt"
cp -a "$root/source/." "$job/build/"
python3 "$root/force_legacy_both_diagnostic.py" "$job/build"
python3 "$root/instrument_final_ideal_solver.py" "$job/build" \
  > "$job/instrument.log"
diff -u "$root/source/src/utils/nrfld_prototype_flags.hpp" \
  "$job/build/src/utils/nrfld_prototype_flags.hpp" > "$job/guard.patch" || true
cd "$job/build"
python3 configure.py --prob=nrfld_lis_performance_ideal --eos=adiabatic \
  --coord=cartesian -b --flux=hlld_fld -nrmgfld -mpi -hdf5 -h5double \
  --cxx=icpx --mpiccmd=mpiicpx > "$job/configure.log"
make clean > "$job/clean.log"
make -j16 > "$job/build.log" 2>&1
sha256sum bin/athena > "$job/binary.sha256"
srun --mpi=pmi2 -n 1 bin/athena -c > "$job/config.txt"
cd "$job/run"
srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 1 \
  /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' -o resources.txt \
  "$job/build/bin/athena" \
  -i "$old/inputs/radiation/athinput.nrfld_performance_ideal_64" \
  time/nlim=16 time/tlim=1.0e99 time/ncycle_out=1000000 \
  problem/dt=1.0e-4 nrfld/smoother=jacobi-rb \
  nrfld/fgmres_restart=10 \
  nrfld/fgmres_mg_predictor_newton_iterations=0 \
  performance/enabled=true performance/warmup=1 \
  output1/dcycle=1000000 output2/dcycle=1000000 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
test -f performance_rank0.json
date -Ins > "$job/complete.txt"
