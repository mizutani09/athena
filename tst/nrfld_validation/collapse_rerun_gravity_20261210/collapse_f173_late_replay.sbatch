#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=10
#SBATCH --ntasks=640
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=collapse_f173_late_gate
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/late_replay/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
old=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116
base="$root/late_replay/job_${SLURM_JOB_ID}"
reader="$old/scripts/read_restart.py"
mkdir -p "$base"
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_WOR92_INEXACT_TRUE_CAP=1e-7
export ATHENA_WOR92_INEXACT_STAGNATION_RATIO=0.9
export ATHENA_WOR92_CENTERED_FACE_TRIAL=1
export ATHENA_WOR92_POSITIVE_NR_GHOST=2
cd "$root"
{
  date -Is
  echo 'purpose=read-only cross-source one-cycle restart replay of accepted saved states'
  echo 'source_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  echo "job=$SLURM_JOB_ID ranks=$SLURM_NTASKS"
  sha256sum athena_f173 data/eos/tomida_extended_nested.tab \
    data/opacity/semenov_optab_extended_rho_m1p2.h5 "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$base/provenance.txt"

for case in edge late; do
  if [[ "$case" == edge ]]; then
    checkpoint="$old/secondcollapse_2000K_20261204/long_chain/target_2000K.rst"
    level=16
  else
    checkpoint="$old/secondcore_table_gate_20261207/refine_job_358484/output/refine_10cycle.final.rst"
    level=22
  fi
  cycle=$(python3 "$reader" "$checkpoint" --field cycle)
  target=$((cycle+1))
  out="$base/$case"
  mkdir -p "$out"
  printf '%s start=%s target=%s level=%s\n' "$case" "$cycle" "$target" "$level" | tee -a "$base/status.txt"
  sha256sum "$checkpoint" > "$base/${case}_restart.sha256"
  set +e
  mpirun -np "$SLURM_NTASKS" "$root/athena_f173" \
    -r "$checkpoint" -d "$out" -t 00:12:00 \
    job/problem_id="f173_${case}_replay" mesh/numlevel="$level" \
    hydro/eos_file_name="$root/data/eos/tomida_extended_nested.tab" \
    hydro/eos_table_clamp=false \
    fld/opacity_table_file="$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" \
    fld/opacity_table_file_type=hdf5 fld/opacity_table_axis=trho \
    fld/opacity_table_domain_policy=clamp \
    fld/opacity_table_planck_format=log10 fld/opacity_table_rosseland_format=log10 \
    time/cfl_number=0.3 time/tlim=10000 time/nlim="$target" time/ncycle_out=1 \
    output1/dt=-1 output1/dcycle=1 output2/dcycle=1000000 \
    output4/dt=-1 output4/dcycle=1000000 \
    nrfld/exact_local_gas_solve=false nrfld/backward_error_convergence=false \
    nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
    nrfld/fgmres_threshold=2e-8 nrfld/fgmres_restart=40 \
    nrfld/fgmres_max_iterations=300 nrfld/fgmres_mg_vcycles=2 \
    > "$base/${case}.log" 2>&1
  code=$?
  set -e
  echo "$code" > "$base/${case}_exit_code.txt"
  if (( code != 0 )); then
    echo "FAIL $case exit=$code" | tee -a "$base/status.txt"
    exit 1
  fi
  result="$out/f173_${case}_replay.final.rst"
  [[ -s "$result" && $(python3 "$reader" "$result" --field cycle) == "$target" ]]
  grep -q '^FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 ' "$base/${case}.log"
  echo "PASS $case cycle=$target" | tee -a "$base/status.txt"
done
