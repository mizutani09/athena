#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:15:00
#SBATCH --job-name=collapse_c11130_short
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/c11130-short-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
checkpoint="$root/production/output/collapse_rerun.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/opacity_gate/c11130_short_job_${SLURM_JOB_ID}"
mkdir -p "$job/output"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 11130 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
cd "$root"
{
  date -Is
  echo 'purpose=read-only c11130 to c11140 accepted-state and opacity clamp gate'
  echo 'source_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  sha256sum "$checkpoint" "$root/athena_f173" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"
set +e
mpirun -np "$SLURM_NTASKS" "$root/athena_f173" -r "$checkpoint" \
  -d "$job/output" -t 00:12:00 \
  job/problem_id=collapse_c11130_short mesh/numlevel=13 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=11140 time/ncycle_out=100 \
  output1/dcycle=1 output2/dcycle=100 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false > "$job/run.log" 2>&1
code=$?
set -e
echo "$code" > "$job/exit_code.txt"
result="$job/output/collapse_c11130_short.final.rst"
if (( code != 0 )) || [[ ! -s "$result" ]] \
  || [[ $(python3 "$reader" "$result" --field cycle) != 11140 ]] \
  || grep -q 'FATAL ERROR' "$job/run.log" \
  || [[ $(grep -c '^\[WOR92_OPACITY_ACCEPTED\] cycle=' "$job/run.log") -lt 10 ]]; then
  echo "FAIL exit=$code" | tee "$job/status.txt"
  exit 1
fi
grep '^FLD_OPACITY_DIAGNOSTICS ' "$job/run.log" | tail -1 > "$job/opacity_diagnostics.txt"
echo 'PASS cycle=11140 active-cell guard' | tee "$job/status.txt"
