#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=collapse_c1490_gate
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/c1490_gate/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
checkpoint="$root/production/output/collapse_rerun.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/c1490_gate/job_${SLURM_JOB_ID}"
mkdir -p "$job"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 1430 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
cd "$root"
{
  date -Is
  echo 'purpose=isolated c1430→1491 Newton acceptance diagnostic'
  echo 'source_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  sha256sum "$checkpoint" "$root/athena_f173" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" "$0"
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"

for variant in exact_off robust_flags accept_max_3e5; do
  unset ATHENA_WOR92_INEXACT_TRUE_CAP ATHENA_WOR92_INEXACT_STAGNATION_RATIO
  unset ATHENA_WOR92_CENTERED_FACE_TRIAL ATHENA_WOR92_POSITIVE_NR_GHOST
  out="$job/$variant"
  mkdir -p "$out"
  args=(nrfld/exact_local_gas_solve=true)
  if [[ "$variant" == exact_off || "$variant" == robust_flags ]]; then
    args=(nrfld/exact_local_gas_solve=false)
  fi
  if [[ "$variant" == robust_flags ]]; then
    export ATHENA_WOR92_INEXACT_TRUE_CAP=1e-7
    export ATHENA_WOR92_INEXACT_STAGNATION_RATIO=0.9
    export ATHENA_WOR92_CENTERED_FACE_TRIAL=1
    export ATHENA_WOR92_POSITIVE_NR_GHOST=2
  fi
  if [[ "$variant" == accept_max_3e5 ]]; then
    args+=(nrfld/nr_accept_max_threshold=3e-5)
  fi
  {
    echo "variant=$variant arguments=${args[*]}"
    env | grep '^ATHENA_' | sort || true
  } > "$job/${variant}_runtime.txt"
  set +e
  mpirun -np "$SLURM_NTASKS" "$root/athena_f173" -r "$checkpoint" \
    -d "$out" -t 00:08:00 \
    job/problem_id="c1490_${variant}" mesh/numlevel=12 \
    time/cfl_number=0.3 time/tlim=10000 time/nlim=1491 time/ncycle_out=1 \
    output1/dcycle=1 output2/dcycle=1000 output4/dcycle=1000000 \
    nrfld/fgmres_threshold=1e-6 nrfld/fgmres_restart=160 \
    nrfld/fgmres_max_iterations=600 nrfld/fgmres_mg_vcycles=3 \
    nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
    "${args[@]}" > "$job/${variant}.log" 2>&1
  code=$?
  set -e
  result="$out/c1490_${variant}.final.rst"
  status=FAIL
  if (( code == 0 )) && [[ -s "$result" ]] \
    && [[ $(python3 "$reader" "$result" --field cycle) == 1491 ]] \
    && grep -q '^FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 ' "$job/${variant}.log" \
    && ! grep -q 'FATAL ERROR' "$job/${variant}.log"; then
    status=PASS
  fi
  printf '%s %s exit=%s\n' "$variant" "$status" "$code" | tee -a "$job/status.txt"
done
