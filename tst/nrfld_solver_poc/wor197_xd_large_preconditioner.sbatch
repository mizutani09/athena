#!/usr/bin/env bash
#SBATCH --job-name=wor199_large_pc
#SBATCH --partition=P-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:12:00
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
printf '275b2087174a0daaf697394aa913b408020cca352911f8c87e31dfe6b6a157e0  incoming/athinput.wor197_cuboid_large\n384ad11fd5e895fff3bccdd81314e6b2382450a0e665e919f33352d001a9cbd6  native-cuboid-athena\nd7987c7bce3071efdc1e6874341ed8c07bd31a318f53bba20abe5b5fb4942833  lis-cuboid-athena\n' | sha256sum -c -
mpirun -np 8 bash -c 'printf "%s\n" "${PMI_RANK:-${PMIX_RANK:-${SLURM_PROCID:-missing}}}"' \
  | sort -u > "$root/logs/large-pc-ranks.txt"
test "$(wc -l < "$root/logs/large-pc-ranks.txt")" -eq 8
printf 'label,exit_code,cycle_complete,rank_times\n' > "$root/logs/large-pc-status.csv"
run_case() {
  local label="$1" binary="$2" method="$3" pc="$4"
  shift 4
  local run="$root/run-large-pc-$label" log="$root/logs/large-pc-$label.log"
  mkdir -p "$run"
  local args=("$binary" -i "$root/incoming/athinput.wor197_cuboid_large"
              -d "$run" output2/dcycle=6 "$@")
  if [[ "$method" == native ]]; then
    args+=(nrfld/linear_solver=fgmres)
  else
    args+=(nrfld/linear_solver=lis_user "nrfld/lis_method=$method"
           "nrfld/lis_preconditioner=$pc" nrfld/lis_allow_adaptive_amr=true)
  fi
  local code=0 complete=0
  WOR199_PC_OUT="$run" timeout 90s mpirun -np 8 bash -c \
    'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_PC_OUT/rank_${PMI_RANK:-${PMIX_RANK:-${SLURM_PROCID:-missing}}}.time" "$@"' \
    bash "${args[@]}" > "$log" 2>&1 || code=$?
  if grep -q 'Terminating on cycle limit' "$log"; then complete=1; fi
  local rank_times
  rank_times=$(find "$run" -maxdepth 1 -name 'rank_*.time' | wc -l)
  printf '%s,%s,%s,%s\n' "$label" "$code" "$complete" "$rank_times" >> "$root/logs/large-pc-status.csv"
}
run_case native_fgmres_mg "$root/native-cuboid-athena" native mg_vcycle
run_case fgmres_none "$root/lis-cuboid-athena" fgmres none
run_case fgmres_jacobi "$root/lis-cuboid-athena" fgmres jacobi
run_case bicgstab_none "$root/lis-cuboid-athena" bicgstab none
run_case mg_rb_1_1 "$root/lis-cuboid-athena" fgmres mg_vcycle nrfld/npresmooth=1 nrfld/npostsmooth=1
run_case mg_rb_2_2 "$root/lis-cuboid-athena" fgmres mg_vcycle
run_case mg_rb_3_3 "$root/lis-cuboid-athena" fgmres mg_vcycle nrfld/npresmooth=3 nrfld/npostsmooth=3
run_case mg_rb_2vc "$root/lis-cuboid-athena" fgmres mg_vcycle nrfld/fgmres_mg_vcycles=2
run_case mg_plain_2_2 "$root/lis-cuboid-athena" fgmres mg_vcycle nrfld/smoother=jacobi
run_case mg_double_2_2 "$root/lis-cuboid-athena" fgmres mg_vcycle nrfld/smoother=jacobi-double
printf 'COMPLETED large preconditioner survey\n'
