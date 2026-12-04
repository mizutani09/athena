#!/usr/bin/env bash
# Short independent native/Lis RSG static-mesh-refinement application gate.
#SBATCH --job-name=wor199_smr_ab
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=/work/mizutaniks/wor199-followup-20261204/smr_ab_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1
ulimit -c 0
root=/work/mizutaniks/wor199-followup-20261204
source_dir="$root/source-smr"
binary="$root/smr-athena"
input="$source_dir/inputs/radiation/athinput.nrfld_conv_star_smr"
profile="$source_dir/inputs/radiation/rsg10_modified_le.dat"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR199_SOURCE_SHA"
test -r "$input" && test -r "$profile" && test -x "$binary"
sha256sum -c "$root/smr-build.sha256"
cycles=${WOR199_CYCLES:-2}
ranks=${SLURM_NTASKS:-16}
test "$ranks" -eq 16
legacy=${WOR199_LEGACY_INTERFACE:-0}
prototype=${ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE:-0}
case "$legacy" in
  0) ;;
  1) export ATHENA_NRFLD_LEGACY_INTERFACE=1;;
  *) echo "Invalid WOR199_LEGACY_INTERFACE=$legacy" >&2; exit 2;;
esac
case "$prototype" in 0|1) ;; *) echo "Invalid conservative prototype=$prototype" >&2; exit 2;; esac
if [[ "$legacy" == 1 && "$prototype" == 1 ]]; then
  echo 'Legacy and conservative prototype cannot both be enabled' >&2; exit 2
fi
runroot="$root/runs/smr_1n_${SLURM_JOB_ID}"
mkdir -p "$runroot"
cp "$input" "$runroot/athinput"
cat >> "$runroot/athinput" <<EOF
<nrfld>
linear_solver = fgmres
linear_preconditioner = mg_vcycle
fgmres_threshold = 1e-6
fgmres_restart = 40
fgmres_max_iterations = 300
fgmres_mg_vcycles = 1
lis_method = fgmres
lis_preconditioner = mg_vcycle
lis_allow_static_amr = true
<problem>
stellar_profile_file = $profile
stellar_hse_profile_file = stellar_hse_profile.dat
<output1>
dcycle = 1
<output2>
dt = -1
dcycle = $cycles
<output3>
dt = -1
dcycle = $cycles
EOF
printf 'source=%s\nbinary=%s\ninput=%s\nprofile=%s\nrun_input=%s\ncycles=%s\nranks=%s\nlegacy_interface=%s\nconservative_prototype=%s\n' \
  "$WOR199_SOURCE_SHA" "$(sha256sum "$binary")" \
  "$(sha256sum "$input")" "$(sha256sum "$profile")" \
  "$(sha256sum "$runroot/athinput")" "$cycles" "$ranks" "$legacy" "$prototype" \
  > "$runroot/manifest.txt"
for solver in native lis; do
  run="$runroot/$solver"; mkdir -p "$run"
  cd "$run"
  selection=fgmres
  if [[ $solver == lis ]]; then selection=lis_user; fi
  export WOR199_RANK_TIME_DIR="$run"
  code=0
  srun --mpi=pmi2 --cpu-bind=cores -N 1 -n "$ranks" bash -c \
    'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_RANK_TIME_DIR/rank_${SLURM_PROCID}.time" "$@"' \
    bash "$binary" -i "$runroot/athinput" -d "$run" \
    time/nlim="$cycles" time/tlim=1e99 time/ncycle_out="$cycles" \
    nrfld/linear_solver="$selection" \
    > stdout.log 2> stderr.log || code=$?
  printf '%s\n' "$code" > status
  if (( code != 0 )) || ! grep -q 'Terminating on cycle limit' stdout.log \
     || grep -q 'FATAL ERROR\|accepted_relaxed' stdout.log stderr.log; then
    printf 'FAILED %s code=%s\n' "$solver" "$code" >&2
    exit 1
  fi
  printf 'PASS %s ranks=%s\n' "$solver" "$ranks"
done
touch "$runroot/complete"
