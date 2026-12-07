#!/bin/bash
# Fixed commit archive, isolated optimized build and three short 64-cube pilots.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor211_build_pilot
#SBATCH --output=/work/mizutaniks/wor211_512cube_20261207/build_pilot_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor211_512cube_20261207
build=$root/build_${SLURM_JOB_ID}
mkdir -p "$build" "$root/bin" "$root/pilot_${SLURM_JOB_ID}"
scontrol show job "$SLURM_JOB_ID" > "$root/slurm_build_${SLURM_JOB_ID}.txt"
module list 2> "$root/modules_${SLURM_JOB_ID}.log"
sha256sum "$root/source_54494.tar.gz" "$root"/input.* \
  > "$root/build_inputs_${SLURM_JOB_ID}.sha256"
tar -xzf "$root/source_54494.tar.gz" -C "$build"
cd "$build"
sha256sum -c "$root/src_manifest.sha256" > "$root/source_check_${SLURM_JOB_ID}.log"
python3 configure.py --prob=nrfld_advect_radiation_pulse --eos=adiabatic \
  --coord=cartesian -mpi -hdf5 -h5double --cxx=icpx \
  --mpiccmd=mpiicpx --flux=hllc -nrmgfld \
  > "$root/configure_${SLURM_JOB_ID}.log"
make clean > "$root/clean_${SLURM_JOB_ID}.log"
make -j16 > "$root/build_${SLURM_JOB_ID}.log" 2>&1
cp bin/athena "$root/bin/wor211"
sha256sum "$root/bin/wor211" > "$root/bin/wor211.sha256"
srun --mpi=pmi2 -n 1 "$root/bin/wor211" -c \
  > "$root/bin/wor211.config.txt"
for case in pulse_static pulse_moving static_equilibrium; do
  run=$root/pilot_${SLURM_JOB_ID}/$case
  mkdir -p "$run"
  cd "$run"
  srun --mpi=pmi2 --cpu-bind=cores -n 1 /usr/bin/time \
    -f 'elapsed_s=%e maxrss_kb=%M' -o resources.txt \
    "$root/bin/wor211" -i "$root/input.$case" \
    mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
    time/nlim=3 performance/enabled=true performance/warmup=1 \
    output1/dcycle=1000000 output2/dcycle=-1 output3/dcycle=-1 \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
  test -f performance_rank0.json
done
date -Ins > "$root/pilot_${SLURM_JOB_ID}/complete.txt"
