#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:20:00
#SBATCH --job-name=w231_guard_defect
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/wor231_guard_defect_20261217/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
diag="$root/opacity_gate/wor231_guard_defect_20261217"
binary="$root/opacity_gate/wor231_wor216_guard_source_20261217/bin/athena"
restart="$root/opacity_gate/wor231_conservative_long_20261215/segments/w231_0017/output/w231_0017.final.rst"
mkdir -p "$diag/output"
[[ $(sha256sum "$binary" | cut -d' ' -f1) == 08353a0252a66ad11be78544f78eebad2480857d95b66fa888c7585b5124ef72 ]]
[[ $(sha256sum "$restart" | cut -d' ' -f1) == cc3b8c68cf36392f93fe3dc46aac7c88f4bde1ac3190be442e22f9dab5e15ad3 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_AMR_MHD_CONSERVE=1 ATHENA_AMR_MHD_MIN_T=13.0
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
unset ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION
{
  date -Is
  sha256sum "$binary" "$restart" "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$diag/provenance_${SLURM_JOB_ID}.txt"
cd "$root"
set +e
mpirun -np "$SLURM_NTASKS" "$binary" -r "$restart" -d "$diag/output" \
  -t 00:12:00 job/problem_id=w231_guard_defect mesh/numlevel=15 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=19886 \
  output1/dcycle=1 output2/dcycle=1000000 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=2 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false > "$diag/run.log" 2>&1
code=$?
set -e
printf 'exit_code=%s\n' "$code" > "$diag/status.txt"
