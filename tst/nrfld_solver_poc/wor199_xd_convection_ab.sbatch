#!/usr/bin/env bash
# Current-source native/Lis A/B from the read-only WOR-187 convection restart.
#SBATCH --job-name=wor199_conv_ab
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor199-lis-scale-20261202/convection_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1
# This multilevel convection family has no validated conservative operator in
# the current source. Reproduce the prior legacy-operator timing as a diagnostic
# A/B only; do not treat its fields as a production acceptance gate.
export ATHENA_NRFLD_LEGACY_INTERFACE=1
ulimit -c 0
root=/work/mizutaniks/wor199-lis-scale-20261202
binary="$root/convection-athena"
seed=/work/mizutaniks/wor91/eos_material_20261120/refine_campaign_20261120/long24_560_344927/out/wor91_material24_long_344927.final.rst
data=/work/mizutaniks/wor91/data
test "$(git -C "$root/source-convection" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
test -x "$binary"; test -r "$seed"; test -d "$data"
sha256sum -c "$root/convection-build.sha256"
nodes=$SLURM_JOB_NUM_NODES
case "$nodes" in 1|5) ranks=$((nodes*112));; *) echo 'Expected 1 or 5 nodes' >&2; exit 2;; esac
cycles=${WOR199_CYCLES:-30}; reps=${WOR199_REPS:-3}; fields=${WOR199_FIELDS:-0}
lis_method=${WOR199_LIS_METHOD:-fgmres}
lis_pc=${WOR199_LIS_PRECONDITIONER:-mg_vcycle}
lis_only=${WOR199_LIS_ONLY:-0}
case "$lis_method" in
  gmres|fgmres|bicgstab|cgs|bicgstabl|gpbicg|tfqmr|bicgsafe|idr1|idrs|orthomin) ;;
  *) echo "Unsupported Lis method: $lis_method" >&2; exit 2;;
esac
case "$lis_pc" in
  none|jacobi|mg_vcycle) ;;
  *) echo "Unsupported Lis preconditioner: $lis_pc" >&2; exit 2;;
esac
if [[ "$lis_pc" == mg_vcycle && "$lis_method" != fgmres ]]; then
  echo 'This survey allows MG only with flexible GMRES' >&2; exit 2
fi
case "$lis_only" in
  0) solvers=(native lis);;
  1) solvers=(lis);;
  *) echo "Invalid WOR199_LIS_ONLY=$lis_only" >&2; exit 2;;
esac
target=$((1651243+cycles))
runroot="$root/runs/convection_${nodes}n_${SLURM_JOB_ID}"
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
printf '\n<nrfld>\nlis_method = %s\nlis_preconditioner = %s\n' \
  "$lis_method" "$lis_pc" >> "$runroot/lis-overlay.in"
printf 'source=%s\nbinary=%s\nseed=%s\nseed_sha=%s\nranks=%s\ncycles=%s\nreps=%s\nfields=%s\nlis_method=%s\nlis_pc=%s\nlis_only=%s\n' \
  "$WOR199_SOURCE_SHA" "$(sha256sum "$binary")" "$seed" \
  "$(sha256sum "$seed")" "$ranks" "$cycles" "$reps" "$fields" \
  "$lis_method" "$lis_pc" "$lis_only" \
  > "$runroot/manifest.txt"
outputs=(output1/dt=-1 output1/dcycle=0)
for n in 2 3 4 5 6 7 8; do outputs+=("output${n}/dt=-1" "output${n}/dcycle=0"); done
if (( fields == 1 )); then
  outputs=(output1/dt=-1 output1/dcycle=1
    output2/dt=-1 output2/dcycle="$cycles"
    output3/dt=-1 output3/dcycle="$cycles")
  for n in 4 5 6 7 8; do outputs+=("output${n}/dt=-1" "output${n}/dcycle=0"); done
fi
fixed=(problem/refine_all_one_level=true
  nrfld/fgmres_threshold=1e-8 nrfld/npresmooth=2 nrfld/npostsmooth=2
  nrfld/fgmres_mg_vcycles=1 nrfld/omega=1.2 nrfld/diagnostic_verbosity=0)
for rep in $(seq 1 "$reps"); do
  for solver in "${solvers[@]}"; do
    run="$runroot/${solver}_r${rep}"; mkdir -p "$run/output"
    ln -s "$data" "$run/data"
    cd "$run"
    args=(nrfld/linear_solver=fgmres)
    if [[ $solver == lis ]]; then
      args=(nrfld/linear_solver=lis_user nrfld/lis_method="$lis_method"
        nrfld/lis_preconditioner="$lis_pc" nrfld/lis_allow_static_amr=true
        nrfld/lis_allow_adaptive_amr=true)
    fi
    export WOR199_RANK_TIME_DIR="$run"
    code=0
    srun --mpi=pmi2 --cpu-bind=cores -N "$nodes" -n "$ranks" \
      --ntasks-per-node=112 bash -c \
      'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_RANK_TIME_DIR/rank_${SLURM_PROCID}.time" "$@"' \
      bash "$binary" -r "$seed" -i "$runroot/lis-overlay.in" -d "$run/output" \
      time/nlim="$target" time/tlim=1e99 time/ncycle_out="$target" \
      "${outputs[@]}" "${fixed[@]}" "${args[@]}" > stdout.log 2> stderr.log || code=$?
    printf '%s\n' "$code" > status
    profiles=$(find output -maxdepth 1 -name 'performance_rank*.json' | wc -l)
    if (( code != 0 )) || ! grep -q 'Terminating on cycle limit' stdout.log \
       || grep -q 'FATAL ERROR\|accepted_relaxed' stdout.log stderr.log \
       || { (( cycles > 1 )) && (( profiles != ranks )); }; then
      printf 'FAILED convection %s rep=%s code=%s\n' "$solver" "$rep" "$code" >&2
      exit 1
    fi
    printf 'PASS convection %s rep=%s ranks=%s\n' "$solver" "$rep" "$ranks"
  done
done
touch "$runroot/complete"
