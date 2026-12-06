#!/bin/bash
# Fixed source, nonmagnetic HD+FLD release build and 1-rank numerical pilot.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=postmerge_hd_fld_build
#SBATCH --output=/work/mizutaniks/fld_postmerge_perf_20261206/hd_fld_weak_20261206/build_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
base=/work/mizutaniks/fld_postmerge_perf_20261206
root=$base/hd_fld_weak_20261206
build=$root/build_${SLURM_JOB_ID}
mkdir -p "$build" "$root/bin" "$root/pilot_${SLURM_JOB_ID}"
module list 2> "$root/modules_${SLURM_JOB_ID}.log"
scontrol show job "$SLURM_JOB_ID" > "$root/slurm_build_${SLURM_JOB_ID}.txt"
hostname > "$root/build_host_${SLURM_JOB_ID}.txt"
sha256sum "$base/athinput.weak64" "$base/src.sha256" > "$root/build_inputs_${SLURM_JOB_ID}.sha256"
cp -a "$base/source/." "$build/"
cd "$build"
python3 configure.py --prob=nrfld_lis_performance_ideal --eos=adiabatic \
  --coord=cartesian -mpi -hdf5 -h5double --cxx=icpx \
  --mpiccmd=mpiicpx --flux=hllc -nrmgfld \
  > "$root/configure_${SLURM_JOB_ID}.log"
make clean > "$root/clean_${SLURM_JOB_ID}.log"
make -j16 > "$root/build_${SLURM_JOB_ID}.log" 2>&1
cp bin/athena "$root/bin/hd_fld"
sha256sum "$root/bin/hd_fld" > "$root/bin/hd_fld.sha256"
srun --mpi=pmi2 -n 1 "$root/bin/hd_fld" -c > "$root/bin/hd_fld.config.txt"
run=$root/pilot_${SLURM_JOB_ID}
cd "$run"
srun --mpi=pmi2 --cpu-bind=cores -n 1 /usr/bin/time \
  -f 'elapsed_s=%e maxrss_kb=%M' -o resources.txt \
  "$root/bin/hd_fld" -i "$base/athinput.weak64" \
  time/nlim=4 mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
  performance/warmup=1 > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
test -f performance_rank0.json
date -Ins > "$run/complete.txt"
