#!/bin/bash
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --job-name=fld_final_pilot2
#SBATCH --output=/work/mizutaniks/fld_final_perf_20261206/pilot2_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
root=/work/mizutaniks/fld_final_perf_20261206
base=$root/pilot3_${SLURM_JOB_ID}
mkdir -p "$base"
sha256sum "$root/athinput.weak64" "$root/bin/hd" "$root/bin/mhd" \
  "$root/bin/mhd_fld" > "$base/sha256.txt"
for variant in hd mhd mhd_fld; do
  run=$base/$variant
  mkdir -p "$run"
  cd "$run"
  srun --mpi=pmi2 --cpu-bind=cores -n 1 /usr/bin/time \
    -f 'elapsed_s=%e maxrss_kb=%M' -o resources.txt \
    "$root/bin/$variant" -i "$root/athinput.weak64" \
    time/nlim=4 mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
    performance/warmup=1 > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  test -f performance_rank0.json
done
touch "$base/complete"
