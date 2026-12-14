#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:20:00
#SBATCH --job-name=collapse_cold_cell
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/cold-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
checkpoint="$root/production/previous_segment_start.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/opacity_gate/cold_cell_20261214"
mkdir -p "$job/pre" "$job/cold"
if [[ ${STAGE:-} == pre ]]; then
  [[ $(python3 "$reader" "$checkpoint" --field cycle) == 10630 ]]
  [[ $(sha256sum "$checkpoint" | awk '{print $1}') == a84e7972dc7d559bc330bd925b2e262585b6f03a13c7c3f9380afcc0fdd86f32 ]]
else
  [[ ${STAGE:-} == cold ]]
  [[ $(cat "$job/pre_status.txt" 2>/dev/null || true) == 'PASS c10885' ]]
fi
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
cd "$root"
{
  date -Is
  echo 'purpose=isolate location of transient c10886 accepted active-cell Tmin near 5 K'
  echo 'source_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  sha256sum "$checkpoint" "$root/athena_f173" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance_${STAGE}_${SLURM_JOB_ID}.txt"
pre="$job/pre/cold_pre.final.rst"
if [[ $STAGE == pre ]]; then
  mpirun -np "$SLURM_NTASKS" "$root/athena_f173" -r "$checkpoint" \
    -d "$job/pre" -t 00:18:00 \
    job/problem_id=cold_pre mesh/numlevel=13 \
    time/cfl_number=0.3 time/tlim=10000 time/nlim=10885 time/ncycle_out=100 \
    output1/dcycle=1 output2/dcycle=1000000 output4/dcycle=1000000 \
    nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
    nrfld/jacobian_check_each_cycle=false > "$job/pre.log" 2>&1
  [[ $(python3 "$reader" "$pre" --field cycle) == 10885 ]]
  echo 'PASS c10885' > "$job/pre_status.txt"
  exit 0
fi
[[ $(python3 "$reader" "$pre" --field cycle) == 10885 ]]
mpirun -np "$SLURM_NTASKS" "$root/athena_f173" -r "$pre" \
  -d "$job/cold" -t 00:18:00 \
  job/problem_id=cold_sample mesh/numlevel=13 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=10890 time/ncycle_out=1 \
  output1/dcycle=1 output2/dcycle=1 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false > "$job/cold.log" 2>&1
[[ $(python3 "$reader" "$job/cold/cold_sample.final.rst" --field cycle) == 10890 ]]
grep '^\[WOR92_OPACITY_ACCEPTED\]' "$job/cold.log" > "$job/accepted_temperature.txt"
grep '^FLD_OPACITY_DIAGNOSTICS ' "$job/cold.log" > "$job/opacity_diagnostics.txt"
echo 'PASS c10885 to c10890 with active-cell snapshots' > "$job/status.txt"
