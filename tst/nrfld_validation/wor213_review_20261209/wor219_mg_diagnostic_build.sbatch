#!/bin/bash
# Isolated diagnostic build from the byte-matched fixed WOR-187 XD source.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor219_mg_build
#SBATCH --output=/work/mizutaniks/wor213_mg_timing_20261209/build_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
root=/work/mizutaniks/wor213_mg_timing_20261209
mkdir -p "$root/bin" "$root/pilot"
module list 2> "$root/build_modules.log"
scontrol show job "$SLURM_JOB_ID" > "$root/build_slurm_job.txt"
cd "$root/build"
sha256sum src/linear_solver/schur_native_fgmres.cpp > "$root/diagnostic_source.sha256"
make -j16 > "$root/make.log" 2>&1
cp bin/athena "$root/bin/mhd_fld_mgdiag"
sha256sum "$root/bin/mhd_fld_mgdiag" > "$root/binary.sha256"
srun --mpi=pmi2 -n 1 "$root/bin/mhd_fld_mgdiag" -c > "$root/bin/config.txt"
cd "$root/pilot"
ATHENA_NRFLD_DIAGNOSTIC_MG_TIME=1 srun --mpi=pmi2 --cpu-bind=cores -n 1 \
  "$root/bin/mhd_fld_mgdiag" -i /work/mizutaniks/fld_postmerge_perf_20261206/athinput.weak64 \
  time/nlim=4 time/tlim=1.0e99 \
  mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
  mesh/x1max=1 mesh/x2max=1 mesh/x3max=1 \
  performance/enabled=true performance/warmup=1 \
  output1/dcycle=1000000 output2/dcycle=-1 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
grep -q '\[LINEAR_FGMRES_MG_TIME\]' stdout.log
! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
date -Ins > "$root/build_complete.txt"
