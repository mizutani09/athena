#!/bin/bash
# Diagnostic run using the already built gravity baseline binary.
# WOR227_ROOT and WOR227_BASE_JOB must identify the independent baseline run.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=wor227_mpi_counts
set -euo pipefail
root=${WOR227_ROOT:?}
base_job=${WOR227_BASE_JOB:?}
out=$root/runs/mpi_counts_${SLURM_JOB_ID}
mkdir -p "$out/run"
binary=$root/runs/gravity_${base_job}/build/bin/athena
test -x "$binary"
sha256sum "$binary" > "$out/binary.sha256"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
mpiicx -O2 -fPIC -shared "$root/source/tst/wor227_cpu_mg/mpi_call_counts.c" \
  -o "$out/libwor227_mpi_counts.so"
sha256sum "$out/libwor227_mpi_counts.so" > "$out/profiler.sha256"

cd "$out/run"
cp "$root/source/inputs/hydro/athinput.jeans_3d" input.template
sed -i '/^<output1>/a dcycle = 1' input.template
sed -i '/^<output2>/a dcycle = 0' input.template
sha256sum input.template > "$out/input.sha256"
export LD_PRELOAD=$out/libwor227_mpi_counts.so
srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 --ntasks-per-node=8 \
  "$binary" -i input.template \
  mesh/nx1=64 mesh/nx2=32 mesh/nx3=32 \
  meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
  time/nlim=6 time/tlim=1e60 \
  output1/dt=-1 output1/dcycle=1 output2/dt=-1 output2/dcycle=0 \
  > "$out/stdout.log" 2> "$out/stderr.log"
grep -q 'Terminating on cycle limit' "$out/stdout.log"
test "$(grep -c 'WOR227_MPI_COUNTS rank=' "$out/stderr.log")" -eq 8
printf 'PASS\n' > "$out/complete"
