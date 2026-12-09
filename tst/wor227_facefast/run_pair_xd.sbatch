#!/bin/bash
# Two AMR numerical gates, A1/B1/B2/A2 with the same allocation.
# Required: WOR227_FACE_ROOT, WOR227_FACE_BUILD_JOB.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_face_ab
set -euo pipefail
root=${WOR227_FACE_ROOT:?}
build=$root/builds/${WOR227_FACE_BUILD_JOB:?}
job=$root/runs/$SLURM_JOB_ID
mkdir -p "$job"
source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE=1
export ATHENA_NRFLD_CONSERVATIVE_SHARED_COEFF=1
export ATHENA_NRFLD_CENTERED_FACE_TRIAL=1
export ATHENA_NRFLD_CONSERVATIVE_DIFFERENCE_JV=0
export ATHENA_NRFLD_EXPERIMENTAL_SERIES_RESISTANCE=1
module list > "$job/modules.txt" 2>&1
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
env | sort | grep '^ATHENA_' > "$job/runtime_env.txt"
sha256sum "$root/scripts/run_pair_xd.sbatch" "$root/input.static_amr" > "$job/inputs.sha256"
cases=(original cubic3d)
if [[ ${WOR227_FACE_LONG:-0} == 1 ]]; then cases=(cubic3d); fi
for case in "${cases[@]}"; do
  if [[ $case == original ]]; then
    ranks=2
    nlim=4
    args=(output2/dcycle=4 time/nlim=4 time/ncycle_out=1000000)
  else
    ranks=8
    nlim=10
    if [[ ${WOR227_FACE_LONG:-0} == 1 ]]; then nlim=100; fi
    args=(mesh/nx2=32 mesh/x2max=1 mesh/nx3=32 mesh/x3max=1
      refinement1/x2max=1 refinement1/x3max=1
      meshblock/nx1=16 meshblock/nx2=16 meshblock/nx3=16
      problem/transverse_amplitude=0.02
      nrfld/diagnostic_verbosity=0
      "output2/dcycle=$nlim" "time/nlim=$nlim" time/ncycle_out=1000000)
  fi
  for arm in A1 B1 B2 A2; do
    if [[ $arm == A* ]]; then variant=baseline; else variant=trial; fi
    binary=$build/$variant/source/bin/athena
    run=$job/$case/$arm
    mkdir -p "$run"
    cp "$root/input.static_amr" "$run/input.used"
    printf '%q ' "${args[@]}" > "$run/runtime.args"
    sha256sum "$binary" "$run/input.used" > "$run/input_binary.sha256"
    squeue -h -w "${SLURMD_NODENAME:?}" -o '%i %P %T %C' > "$run/coscheduled_before.txt"
    cd "$run"
    srun --mpi=pmi2 --cpu-bind=cores -N1 -n"$ranks" --ntasks-per-node="$ranks" \
      "$binary" -i input.used "${args[@]}" > stdout.log 2> stderr.log
    squeue -h -w "$SLURMD_NODENAME" -o '%i %P %T %C' > "$run/coscheduled_after.txt"
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
    test "$(grep -c '^\[NR\] status=converged' stdout.log)" -eq "$nlim"
    sha256sum ./*.hst ./*.athdf > "$run/outputs.sha256"
  done
done
printf 'PASS\n' > "$job/complete"
