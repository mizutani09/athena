#!/usr/bin/env bash
#SBATCH --job-name=wor199_cuboid_survey
#SBATCH --partition=P-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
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
printf '6420924ba9349281dad6c996c52ebb409037879ecb21c2d01f5a1435f8b088b7  incoming/wor199-adaptive-3d-cuboid-v2-input\n384ad11fd5e895fff3bccdd81314e6b2382450a0e665e919f33352d001a9cbd6  native-cuboid-athena\nd7987c7bce3071efdc1e6874341ed8c07bd31a318f53bba20abe5b5fb4942833  lis-cuboid-athena\n' | sha256sum -c -
mpirun -np 8 hostname | sort -u > "$root/logs/cuboid-survey-hosts.txt"
test "$(wc -l < "$root/logs/cuboid-survey-hosts.txt")" -eq 2
printf 'method,preconditioner,exit_code,cycle_complete\n' > "$root/logs/cuboid-survey-status.csv"
for method in gmres fgmres bicgstab cgs bicgstabl gpbicg tfqmr bicgsafe idr1 idrs orthomin; do
  for pc in none jacobi; do
    name="${method}_${pc}"
    mkdir -p "$root/run-cuboid-survey-$name"
    code=0
    timeout 35s mpirun -np 8 "$root/lis-cuboid-athena" \
      -i "$root/incoming/wor199-adaptive-3d-cuboid-v2-input" \
      -d "$root/run-cuboid-survey-$name" output2/dcycle=6 \
      nrfld/linear_solver=lis_user nrfld/lis_method="$method" \
      nrfld/lis_preconditioner="$pc" nrfld/lis_allow_adaptive_amr=true \
      > "$root/logs/cuboid-survey-$name.log" 2>&1 || code=$?
    complete=0
    if grep -q 'Terminating on cycle limit' "$root/logs/cuboid-survey-$name.log"; then complete=1; fi
    printf '%s,%s,%s,%s\n' "$method" "$pc" "$code" "$complete" >> "$root/logs/cuboid-survey-status.csv"
  done
done
name=fgmres_mg_vcycle
mkdir -p "$root/run-cuboid-survey-$name"
code=0
timeout 35s mpirun -np 8 "$root/lis-cuboid-athena" \
  -i "$root/incoming/wor199-adaptive-3d-cuboid-v2-input" \
  -d "$root/run-cuboid-survey-$name" output2/dcycle=6 \
  nrfld/linear_solver=lis_user nrfld/lis_method=fgmres \
  nrfld/lis_preconditioner=mg_vcycle nrfld/lis_allow_adaptive_amr=true \
  > "$root/logs/cuboid-survey-$name.log" 2>&1 || code=$?
complete=0
if grep -q 'Terminating on cycle limit' "$root/logs/cuboid-survey-$name.log"; then complete=1; fi
printf 'fgmres,mg_vcycle,%s,%s\n' "$code" "$complete" >> "$root/logs/cuboid-survey-status.csv"
printf 'COMPLETED 23-condition two-node solver survey\n'
