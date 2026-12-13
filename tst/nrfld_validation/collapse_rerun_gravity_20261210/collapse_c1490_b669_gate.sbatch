#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=collapse_c1490_b669
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/c1490_gate/b669-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
old=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116
binary="$old/source_selective_hlle_20261207/bin/athena"
checkpoint="$root/production/output/collapse_rerun.final.rst"
reader="$old/scripts/read_restart.py"
job="$root/c1490_gate/b669_job_${SLURM_JOB_ID}"
mkdir -p "$job/output"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 1430 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE=1
export ATHENA_NRFLD_CONSERVATIVE_SHARED_COEFF=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_NRFLD_EXPERIMENTAL_VARIABLE_LIMITER=1
export ATHENA_NRFLD_EXPERIMENTAL_COUPLED=1
export ATHENA_NRFLD_EXPERIMENTAL_REGRID=1
export ATHENA_NRFLD_CONSERVATIVE_DIFFERENCE_JV=0
export ATHENA_WOR92_INEXACT_TRUE_CAP=1e-7
export ATHENA_WOR92_INEXACT_STAGNATION_RATIO=0.9
export ATHENA_WOR92_CENTERED_FACE_TRIAL=1
export ATHENA_WOR92_POSITIVE_NR_GHOST=2
export ATHENA_COLLAPSE_SELECTIVE_HLLE=1
cd "$root"
{
  date -Is
  echo 'purpose=isolated cross-source c1430→1530 replay; production state unchanged'
  echo 'source_commit=b669a8b3de8b77a8a6f9dc9b6bd4900d6a410eec'
  sha256sum "$checkpoint" "$binary" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"
set +e
mpirun -np "$SLURM_NTASKS" "$binary" -r "$checkpoint" \
  -d "$job/output" -t 00:25:00 \
  job/problem_id=c1490_b669 mesh/numlevel=12 \
  hydro/eos_file_name="$root/data/eos/tomida_extended_nested.tab" \
  hydro/eos_table_clamp=false \
  fld/opacity_table_file="$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" \
  fld/opacity_table_file_type=hdf5 fld/opacity_table_axis=trho \
  fld/opacity_table_domain_policy=clamp \
  fld/opacity_table_planck_format=log10 fld/opacity_table_rosseland_format=log10 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=1530 time/ncycle_out=1 \
  output1/dcycle=1 output2/dcycle=100 output4/dcycle=1000000 \
  nrfld/exact_local_gas_solve=true nrfld/fgmres_threshold=1e-6 \
  nrfld/fgmres_restart=160 nrfld/fgmres_max_iterations=600 \
  nrfld/fgmres_mg_vcycles=3 nrfld/diagnostic_verbosity=0 \
  nrfld/jacobian_check=false > "$job/run.log" 2>&1
code=$?
set -e
echo "$code" > "$job/exit_code.txt"
result="$job/output/c1490_b669.final.rst"
if (( code != 0 )) || [[ ! -s "$result" ]] \
  || [[ $(python3 "$reader" "$result" --field cycle) != 1530 ]] \
  || ! grep -q '^FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 ' "$job/run.log" \
  || grep -q 'FATAL ERROR' "$job/run.log"; then
  echo "FAIL exit=$code" | tee "$job/status.txt"
  exit 1
fi
echo 'PASS cycle=1530' | tee "$job/status.txt"
