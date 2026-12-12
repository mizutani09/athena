#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=10
#SBATCH --ntasks=640
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=collapse_edge_source_gate
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/edge_source_gate/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
old=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116
checkpoint="$old/secondcollapse_2000K_20261204/long_chain/target_2000K.rst"
reader="$old/scripts/read_restart.py"
job="$root/edge_source_gate/job_${SLURM_JOB_ID}"
mkdir -p "$job"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 20800 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
cd "$root"
{
  date -Is
  echo 'purpose=one-cycle read-only cross-source replay of old EOS-edge state'
  echo 'runtime=production NR and FGMRES parameters; old checkpoint is not a matched new trajectory'
  sha256sum "$checkpoint" "$root/athena_f173" \
    "$old/source_selective_hlle_20261207/bin/athena" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" "$0"
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"
for variant in f173 b669; do
  if [[ "$variant" == f173 ]]; then
    binary="$root/athena_f173"
  else
    binary="$old/source_selective_hlle_20261207/bin/athena"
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
  fi
  out="$job/$variant"
  mkdir -p "$out"
  {
    echo "variant=$variant binary=$binary"
    sha256sum "$binary"
    env | grep '^ATHENA_' | sort || true
  } > "$job/${variant}_runtime.txt"
  set +e
  mpirun -np "$SLURM_NTASKS" "$binary" -r "$checkpoint" \
    -d "$out" -t 00:12:00 \
    job/problem_id="edge_${variant}" mesh/numlevel=16 \
    hydro/eos_file_name="$root/data/eos/tomida_extended_nested.tab" \
    hydro/eos_table_clamp=false \
    fld/opacity_table_file="$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" \
    fld/opacity_table_file_type=hdf5 fld/opacity_table_axis=trho \
    fld/opacity_table_domain_policy=clamp \
    fld/opacity_table_planck_format=log10 fld/opacity_table_rosseland_format=log10 \
    time/cfl_number=0.3 time/tlim=10000 time/nlim=20801 time/ncycle_out=1 \
    output1/dt=-1 output1/dcycle=1 output2/dcycle=1000000 \
    output4/dt=-1 output4/dcycle=1000000 \
    nrfld/exact_local_gas_solve=true nrfld/fgmres_threshold=1e-6 \
    nrfld/fgmres_restart=160 nrfld/fgmres_max_iterations=600 \
    nrfld/fgmres_mg_vcycles=3 nrfld/diagnostic_verbosity=0 \
    nrfld/jacobian_check=false \
    > "$job/${variant}.log" 2>&1
  code=$?
  set -e
  result="$out/edge_${variant}.final.rst"
  status=FAIL
  if (( code == 0 )) && [[ -s "$result" ]] \
    && [[ $(python3 "$reader" "$result" --field cycle) == 20801 ]] \
    && grep -q '^FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 ' "$job/${variant}.log"; then
    status=PASS
  fi
  printf '%s %s exit=%s\n' "$variant" "$status" "$code" | tee -a "$job/status.txt"
done
