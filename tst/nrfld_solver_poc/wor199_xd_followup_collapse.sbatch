#!/usr/bin/env bash
# Current-source native/Lis A/B from a read-only nonmagnetic table-EOS collapse restart.
#SBATCH --job-name=wor199_coll_follow
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor199-followup-20261204/collapse_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1
ulimit -c 0
root=/work/mizutaniks/wor199-followup-20261204
binary="$root/collapse-athena"
seed=${WOR199_SEED:-/work/mizutaniks/output/fld/collapse/wor92_xd_20261107/debug/job_337766/output/cfl030_flux_precision16_local.final.rst}
seed_cycle=${WOR199_SEED_CYCLE:-14}
seed_numlevel=${WOR199_SEED_NUMLEVEL:-6}
data=/work/mizutaniks/output/fld/collapse/wor92_xd_20261107/bundle/data
test "$(git -C "$root/source-collapse" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
test -x "$binary"; test -r "$seed"; test -d "$data"
checkpoint_numlevel=$(LC_ALL=C grep -a -m1 '^numlevel' "$seed" | awk '{print $3}')
test "$checkpoint_numlevel" = "$seed_numlevel" || {
  echo "Restart numlevel=$checkpoint_numlevel but requested $seed_numlevel" >&2; exit 2;
}
sha256sum -c "$root/collapse-build.sha256"
nodes=$SLURM_JOB_NUM_NODES
case "$nodes" in
  1) ranks=${WOR199_RANKS:-64};;
  5) ranks=${WOR199_RANKS:-560};;
  *) echo 'Expected 1 or 5 nodes' >&2; exit 2;;
esac
if (( ranks < 1 || ranks > 112 * nodes )); then
  echo "Invalid ranks=$ranks for nodes=$nodes" >&2; exit 2
fi
if (( ranks > ${SLURM_NTASKS:-0} )); then
  echo "Requested ranks=$ranks exceed allocated SLURM_NTASKS=${SLURM_NTASKS:-unset}" >&2
  exit 2
fi
cycles=${WOR199_CYCLES:-4}; reps=${WOR199_REPS:-1}; fields=${WOR199_FIELDS:-1}
linear_tol=${WOR199_LINEAR_TOL:-1e-8}
max_iterations=${WOR199_MAX_ITERATIONS:-300}
if (( max_iterations < 1 || max_iterations > 1000 )); then
  echo "Invalid Krylov iteration cap=$max_iterations" >&2; exit 2
fi
mg_vcycles=${WOR199_MG_VCYCLES:-1}
smoother=${WOR199_SMOOTHER:-jacobi-rb}
sweeps=${WOR199_SMOOTH_SWEEPS:-2}
if (( mg_vcycles < 1 || mg_vcycles > 3 )); then
  echo "Invalid mg_vcycles=$mg_vcycles" >&2; exit 2
fi
case "$smoother" in
  jacobi|jacobi-rb) ;;
  *) echo "Invalid smoother=$smoother" >&2; exit 2;;
esac
if (( sweeps < 1 || sweeps > 3 )); then
  echo "Invalid smoother sweeps=$sweeps" >&2; exit 2
fi
target=$((seed_cycle+cycles))
runroot="$root/runs/collapse_${nodes}n_${SLURM_JOB_ID}"
mkdir -p "$runroot"
cat > "$runroot/lis-overlay.in" <<'EOF'
<nrfld>
lis_method = fgmres
lis_preconditioner = mg_vcycle
lis_allow_static_amr = true
lis_allow_adaptive_amr = true
<performance>
enabled = true
warmup = 1
EOF
printf 'source=%s\nbinary=%s\nseed=%s\nseed_sha=%s\nseed_cycle=%s\nseed_numlevel=%s\nranks=%s\ncycles=%s\nreps=%s\nfields=%s\nlinear_tol=%s\nmax_iterations=%s\nmg_vcycles=%s\nsmoother=%s\nsweeps=%s\n' \
  "$WOR199_SOURCE_SHA" "$(sha256sum "$binary")" "$seed" \
  "$(sha256sum "$seed")" "$seed_cycle" "$seed_numlevel" "$ranks" "$cycles" "$reps" "$fields" "$linear_tol" "$max_iterations" "$mg_vcycles" "$smoother" "$sweeps" \
  > "$runroot/manifest.txt"
printf 'overlay_sha=%s\n' "$(sha256sum "$runroot/lis-overlay.in")" >> "$runroot/manifest.txt"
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
export ATHENA_NRFLD_MG_PREDICTOR_CYCLE=MGI
export ATHENA_NRFLD_MG_PREDICTOR_VCYCLES=1
export ATHENA_NRFLD_MG_PREDICTOR_NEWTON_ITERATIONS=0
export ATHENA_NRFLD_MG_PREDICTOR_MAX_FACTOR=0.5
export ATHENA_NRFLD_INPLACE_RESIDUAL=0
outputs=(output1/dt=-1 output1/dcycle=0)
for n in 2 3 4 5 6; do outputs+=("output${n}/dt=-1" "output${n}/dcycle=0"); done
if (( fields == 1 )); then
  outputs=(output1/dt=-1 output1/dcycle=1
    output2/dt=-1 output2/dcycle="$cycles"
    output3/dt=-1 output3/dcycle="$cycles")
  for n in 4 5 6; do outputs+=("output${n}/dt=-1" "output${n}/dcycle=0"); done
fi
fixed=(mesh/numlevel="$seed_numlevel" time/cfl_number=0.3 time/xorder=2
  nrfld/fgmres_threshold="$linear_tol" nrfld/fgmres_restart=40
  nrfld/fgmres_max_iterations="$max_iterations" nrfld/fgmres_mg_vcycles="$mg_vcycles"
  nrfld/symmetric_rb_sweeps=false nrfld/npresmooth="$sweeps" nrfld/npostsmooth="$sweeps"
  nrfld/omega=1.0 nrfld/smoother="$smoother" nrfld/diagnostic_verbosity=0)
for rep in $(seq 1 "$reps"); do
  for solver in native lis; do
    run="$runroot/${solver}_r${rep}"; mkdir -p "$run/output"
    ln -s "$data" "$run/data"
    cd "$run"
    args=(nrfld/linear_solver=fgmres)
    if [[ $solver == lis ]]; then
      args=(nrfld/linear_solver=lis_user nrfld/lis_method=fgmres
        nrfld/lis_preconditioner=mg_vcycle nrfld/lis_allow_static_amr=true
        nrfld/lis_allow_adaptive_amr=true)
    fi
    export WOR199_RANK_TIME_DIR="$run"
    code=0
    srun --mpi=pmi2 --cpu-bind=cores -N "$nodes" -n "$ranks" \
      --ntasks-per-node="$((ranks/nodes))" bash -c \
      'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_RANK_TIME_DIR/rank_${SLURM_PROCID}.time" "$@"' \
      bash "$binary" -r "$seed" -i "$runroot/lis-overlay.in" -d "$run/output" \
      time/nlim="$target" time/tlim=1e99 time/ncycle_out="$target" \
      "${outputs[@]}" "${fixed[@]}" "${args[@]}" > stdout.log 2> stderr.log || code=$?
    printf '%s\n' "$code" > status
    profiles=$(find output -maxdepth 1 -name 'performance_rank*.json' | wc -l)
    if (( code != 0 )) || ! grep -q 'Terminating on cycle limit' stdout.log \
       || grep -q 'FATAL ERROR\|accepted_relaxed' stdout.log stderr.log \
       || { (( cycles > 1 )) && (( profiles != ranks )); }; then
      printf 'FAILED collapse %s rep=%s code=%s\n' "$solver" "$rep" "$code" >&2
      exit 1
    fi
    printf 'PASS collapse %s rep=%s ranks=%s\n' "$solver" "$rep" "$ranks"
  done
done
touch "$runroot/complete"
