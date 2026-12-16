#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=w231_native_retry
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/wor231_native_retry_gate_20261216/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
src="$root/opacity_gate/wor231_native_retry_source_20261216"
gate="$root/opacity_gate/wor231_native_retry_gate_20261216"
restart="$root/opacity_gate/wor231_conservative_long_20261215/segments/w231_0017/output/w231_0017.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
mkdir -p "$gate/output"
[[ $(sha256sum "$src/src/newton_raphson/Newton_Raphson_driver.cpp" | cut -d' ' -f1) == cf271b9553a02c951b75bb436dc48118855a10439efe5e07e69e9315b7626671 ]]
[[ $(sha256sum "$src/src/mesh/mesh_refinement.cpp" | cut -d' ' -f1) == d106031500023ec291cf22bb8c3bfbd798df2eb7f5363f6866bb16ed5050f510 ]]
[[ $(sha256sum "$restart" | cut -d' ' -f1) == cc3b8c68cf36392f93fe3dc46aac7c88f4bde1ac3190be442e22f9dab5e15ad3 ]]
[[ $(python3 "$reader" "$restart" --field cycle) == 19885 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_AMR_MHD_CONSERVE=1
export ATHENA_AMR_MHD_MIN_T=13.0
export ATHENA_AMR_MHD_REMAP_TRACE=1
unset ATHENA_AMR_MHD_THERMAL_REMAP ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION
cd "$src"
make -j16 > "$gate/build.log" 2>&1
{
  date -Is
  sha256sum src/newton_raphson/Newton_Raphson_driver.cpp \
    src/mesh/mesh_refinement.cpp bin/athena "$restart" "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$gate/provenance_${SLURM_JOB_ID}.txt"
cd "$root"
mpirun -np "$SLURM_NTASKS" "$src/bin/athena" -r "$restart" -d "$gate/output" \
  -t 00:17:00 job/problem_id=w231_native_retry mesh/numlevel=15 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=19895 \
  output1/dcycle=1 output2/dcycle=1 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false > "$gate/run.log" 2>&1
[[ $(python3 "$reader" "$gate/output/w231_native_retry.final.rst" --field cycle) == 19895 ]]
grep '^\[NR_TANGENTIAL_FULL_RETRY\]' "$gate/run.log" > "$gate/retry.txt"
grep '^FLD_OPACITY_DIAGNOSTICS ' "$gate/run.log" | tail -1 > "$gate/opacity.txt"
[[ $(wc -l < "$gate/retry.txt") -ge 2 ]]
[[ $(wc -l < "$gate/opacity.txt") -eq 1 ]]
echo 'PASS c19885..19895' > "$gate/status.txt"
