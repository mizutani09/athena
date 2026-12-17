#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:25:00
#SBATCH --job-name=w231_c19885_pc
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/wor231_c19885_precond_20261217/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
diag="$root/opacity_gate/wor231_c19885_precond_20261217"
binary="$root/opacity_gate/wor231_native_retry_source_20261216/bin/athena"
restart="$root/opacity_gate/wor231_conservative_long_20261215/segments/w231_0017/output/w231_0017.final.rst"
mkdir -p "$diag"
[[ $(sha256sum "$binary" | cut -d' ' -f1) == 3e94afd0cf7024ec284e08a8869c942f6e3467842a464a4ba8b09930d7195d76 ]]
[[ $(sha256sum "$restart" | cut -d' ' -f1) == cc3b8c68cf36392f93fe3dc46aac7c88f4bde1ac3190be442e22f9dab5e15ad3 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_AMR_MHD_CONSERVE=1 ATHENA_AMR_MHD_MIN_T=13.0
unset ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION
{
  date -Is
  sha256sum "$binary" "$restart" "$0"
  scontrol show job "$SLURM_JOB_ID"
} > "$diag/provenance_${SLURM_JOB_ID}.txt"
for arm in mg1 jacobi; do
  out="$diag/$arm"
  mkdir -p "$out/output"
  if [[ "$arm" == mg1 ]]; then
    options=(nrfld/linear_preconditioner=mg_vcycle nrfld/fgmres_mg_vcycles=1)
  else
    options=(nrfld/linear_preconditioner=jacobi nrfld/fgmres_mg_vcycles=3)
  fi
  cd "$root"
  set +e
  mpirun -np "$SLURM_NTASKS" "$binary" -r "$restart" -d "$out/output" \
    -t 00:08:00 job/problem_id="$arm" mesh/numlevel=15 \
    time/cfl_number=0.3 time/tlim=10000 time/nlim=19886 \
    output1/dcycle=1 output2/dcycle=1000000 output4/dcycle=1000000 \
    nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
    nrfld/jacobian_check_each_cycle=false "${options[@]}" > "$out/run.log" 2>&1
  code=$?
  set -e
  printf '%s exit=%s\n' "$arm" "$code" | tee -a "$diag/status_${SLURM_JOB_ID}.txt"
done
