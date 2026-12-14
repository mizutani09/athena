#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=collapse_opacity_probe
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
checkpoint="$root/production/previous_segment_start.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/opacity_gate/job_${SLURM_JOB_ID}"
mkdir -p "$job/output"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 10630 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
cd "$root"
{
  date -Is
  echo 'purpose=first out-of-domain opacity lookup from production c10630 state'
  echo 'source_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  sha256sum "$checkpoint" "$root/athena_f173" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"
set +e
mpirun -np "$SLURM_NTASKS" "$root/athena_f173" -r "$checkpoint" \
  -d "$job/output" -t 00:28:00 \
  job/problem_id=collapse_opacity_probe mesh/numlevel=13 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=11130 time/ncycle_out=100 \
  output1/dcycle=1000 output2/dcycle=1000 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false \
  fld/opacity_accepted_state_guard=false \
  fld/opacity_table_domain_policy=error > "$job/run.log" 2>&1
code=$?
set -e
echo "$code" > "$job/exit_code.txt"
if grep -q 'opacity lookup is outside the table domain' "$job/run.log"; then
  echo "FIRST_OOD_IDENTIFIED exit=$code" | tee "$job/status.txt"
elif (( code == 0 )) && ! grep -q 'FATAL ERROR' "$job/run.log"; then
  echo 'NO_OOD_BEFORE_EXIT' | tee "$job/status.txt"
else
  echo "OTHER_FAILURE exit=$code" | tee "$job/status.txt"
fi
