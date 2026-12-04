#!/usr/bin/env bash
#SBATCH --job-name=wor199_large_pc_repeat
#SBATCH --partition=P-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor199-lis-20261130/logs/%x_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
for var in CPATH LIBRARY_PATH LD_LIBRARY_PATH; do
  IFS=: read -r -a entries <<< "${!var:-}"
  filtered=()
  for entry in "${entries[@]}"; do
    case "$entry" in /work/opt/local/miniconda3/py312_24.9.2/*) ;; *) filtered+=("$entry") ;; esac
  done
  export "$var=$(IFS=:; printf '%s' "${filtered[*]}")"
done
root=/work/mizutaniks/wor199-lis-20261130
cd "$root"
printf '275b2087174a0daaf697394aa913b408020cca352911f8c87e31dfe6b6a157e0  incoming/athinput.wor197_cuboid_large\n4d7aad646fbadd9dc3d565381932e728a4c24d6b9e8e9da970322d0efe178776  incoming/athinput.wor197_cuboid_large_2vc\n384ad11fd5e895fff3bccdd81314e6b2382450a0e665e919f33352d001a9cbd6  native-cuboid-athena\nd7987c7bce3071efdc1e6874341ed8c07bd31a318f53bba20abe5b5fb4942833  lis-cuboid-athena\n' | sha256sum -c -
printf 'label,repeat,exit_code,cycle_complete,rank_times\n' > "$root/logs/large-pc-repeat-status.csv"
run_case() {
  local label="$1" repeat="$2" binary="$3" input="$4" method="$5" pc="$6"
  shift 6
  local run="$root/run-large-pc-repeat-$label-$repeat"
  local log="$root/logs/large-pc-repeat-$label-$repeat.log"
  mkdir -p "$run"
  local args=("$binary" -i "$input" -d "$run" output2/dcycle=6 "$@")
  if [[ "$method" == native ]]; then
    args+=(nrfld/linear_solver=fgmres)
  else
    args+=(nrfld/linear_solver=lis_user "nrfld/lis_method=$method"
           "nrfld/lis_preconditioner=$pc" nrfld/lis_allow_adaptive_amr=true)
  fi
  local code=0 complete=0 rank_times
  WOR199_PC_OUT="$run" timeout 75s mpirun -np 8 bash -c \
    'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_PC_OUT/rank_${PMI_RANK:-${PMIX_RANK:-${SLURM_PROCID:-missing}}}.time" "$@"' \
    bash "${args[@]}" > "$log" 2>&1 || code=$?
  if grep -q 'Terminating on cycle limit' "$log"; then complete=1; fi
  rank_times=$(find "$run" -maxdepth 1 -name 'rank_*.time' | wc -l)
  printf '%s,%s,%s,%s,%s\n' "$label" "$repeat" "$code" "$complete" "$rank_times" \
    >> "$root/logs/large-pc-repeat-status.csv"
}
for repeat in 1 2 3; do
  run_case native_fgmres_mg "$repeat" "$root/native-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large" native mg_vcycle
  run_case fgmres_none "$repeat" "$root/lis-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large" fgmres none
  run_case fgmres_jacobi "$repeat" "$root/lis-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large" fgmres jacobi
  run_case bicgstab_none "$repeat" "$root/lis-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large" bicgstab none
  run_case mg_rb_1_1 "$repeat" "$root/lis-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large" fgmres mg_vcycle \
    nrfld/npresmooth=1 nrfld/npostsmooth=1
  run_case mg_rb_2_2 "$repeat" "$root/lis-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large" fgmres mg_vcycle
  run_case mg_plain_2_2 "$repeat" "$root/lis-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large" fgmres mg_vcycle \
    nrfld/smoother=jacobi
  run_case mg_double_2_2 "$repeat" "$root/lis-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large" fgmres mg_vcycle \
    nrfld/smoother=jacobi-double
  run_case mg_rb_2vc "$repeat" "$root/lis-cuboid-athena" \
    "$root/incoming/athinput.wor197_cuboid_large_2vc" fgmres mg_vcycle
done
printf 'COMPLETED 27 large preconditioner repeats\n'
