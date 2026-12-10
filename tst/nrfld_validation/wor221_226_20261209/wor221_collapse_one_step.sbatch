#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=128
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor221_collapse
#SBATCH --output=/work/mizutaniks/wor221_124_collab_20261210/slurm-%j.out

set -euo pipefail
method=${WOR221_METHOD:?set WOR221_METHOD}
case "$method" in
  no_pc) solver=fgmres; preconditioner=none; vcycles=1; tolerance=2e-8 ;;
  fgmres_mg) solver=fgmres; preconditioner=mg_vcycle; vcycles=2; tolerance=2e-8 ;;
  fixed_mg) solver=fgmres; preconditioner=mg_vcycle; vcycles=2; tolerance=2e-8 ;;
  production_mg) solver=mg; preconditioner=mg_vcycle; vcycles=2; tolerance=2e-8 ;;
  strict_ref) solver=fgmres; preconditioner=mg_vcycle; vcycles=2; tolerance=1e-12 ;;
  *) echo "unknown WOR221_METHOD=$method" >&2; exit 2 ;;
esac

root=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116
base="$root/secondcore_table_gate_20261207"
work=/work/mizutaniks/wor221_124_collab_20261210
source_dir=${WOR221_SOURCE_DIR:-$work/build_diag_v2}
checkpoint="$base/refine_job_358498_stage_3/output/refine_10cycle.final.rst"
eos="$base/tables/tomida_extended_nested.tab"
opacity="$base/tables/semenov_optab_extended_rho_m1p2.h5"
reader="$root/scripts/read_restart.py"
job="$work/collapse_${method}_${SLURM_JOB_ID}"
mkdir -p "$job/output" "$job/history"
input_args=()
pc_args=()
if [[ $solver == mg ]]; then
  printf '<nrfld>\n<par_end>\n' > "$job/overlay.input"
else
  printf '<nrfld>\nlinear_preconditioner = %s\n<par_end>\n' "$preconditioner" > "$job/overlay.input"
  input_args=(-i "$job/overlay.input")
  pc_args=("nrfld/linear_preconditioner=$preconditioner")
fi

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
unset ATHENA_NRFLD_FGMRES_REFINEMENT_STEPS || true
unset ATHENA_NRFLD_FGMRES_REFINEMENT_ETA_TRIGGER || true
unset ATHENA_NRFLD_TANGENTIAL_POSITIVITY_FALLBACK || true
if [[ $method == fixed_mg ]]; then
  export ATHENA_WOR221_MG_DIAGNOSTIC=1
  export ATHENA_WOR221_MG_DIAGNOSTIC_DIR="$job/history"
elif [[ $method == production_mg ]]; then
  export ATHENA_WOR221_PRODUCTION_MG_HISTORY=1
  export ATHENA_WOR221_PRODUCTION_MG_CLOCK=1
else
  export ATHENA_WOR221_FULL_HISTORY_DIR="$job/history"
fi
if [[ $method == strict_ref ]]; then
  unset ATHENA_WOR92_INEXACT_TRUE_CAP ATHENA_WOR92_INEXACT_STAGNATION_RATIO
fi

{
  date -Is
  printf 'method=%s solver=%s preconditioner=%s vcycles=%s threshold=%s\n' "$method" "$solver" "$preconditioner" "$vcycles" "$tolerance"
  echo 'actual_run_source=b669a8b3de8b77a8a6f9dc9b6bd4900d6a410eec'
  echo 'publication_source=54494e9ee31c8abf87e2a7b9429748516383dd5d'
  sha256sum "$checkpoint" "$source_dir/bin/athena" "$eos" "$opacity" "$job/overlay.input" "$0"
  sha256sum "$source_dir/src/linear_solver/schur_native_fgmres.cpp"
  module list 2>&1
  env | grep '^ATHENA_' | sort
} > "$job/provenance.txt"

cd "$source_dir"
set +e
/usr/bin/time -v -o "$job/resources.txt" \
  mpirun -np "$SLURM_NTASKS" bin/athena \
    -r "$checkpoint" "${input_args[@]}" -d "$job/output" -t 00:25:00 \
    job/problem_id=refine_10cycle mesh/numlevel=22 \
    hydro/eos_file_name="$eos" hydro/eos_table_clamp=false \
    fld/opacity_table_file="$opacity" fld/opacity_table_file_type=hdf5 \
    fld/opacity_table_axis=trho fld/opacity_table_domain_policy=clamp \
    fld/opacity_table_planck_format=log10 \
    fld/opacity_table_rosseland_format=log10 \
    time/cfl_number=0.3 time/tlim=10000 time/nlim=22554 \
    time/ncycle_out=1 time/xorder=2 \
    output1/dt=-1 output1/dcycle=1 \
    output2/dcycle=1000000 output2/variable=cons,prim,uov \
    output4/dt=-1 output4/dcycle=1000000 \
    nrfld/diagnostic_verbosity=0 \
    nrfld/backward_error_convergence=false \
    nrfld/exact_local_gas_solve=false \
    nrfld/jacobian_check=false nrfld/jacobian_check_each_cycle=false \
    nrfld/linear_solver="$solver" \
    "${pc_args[@]}" \
    nrfld/fgmres_threshold="$tolerance" nrfld/fgmres_restart=40 \
    nrfld/fgmres_max_iterations=300 nrfld/fgmres_mg_vcycles="$vcycles" \
    > "$job/run.log" 2>&1
code=$?
set -e
echo "$code" > "$job/exit_code.txt"
if (( code != 0 )); then
  echo "FAIL exit=$code" | tee "$job/status.txt"
  exit 1
fi
cycle=$(python3 "$reader" "$job/output/refine_10cycle.final.rst" --field cycle)
if [[ $cycle != 22554 ]]; then
  echo "FAIL cycle=$cycle" | tee "$job/status.txt"
  exit 1
fi
echo "PASS cycle=$cycle" | tee "$job/status.txt"
