#!/usr/bin/env bash
#SBATCH --job-name=wor199_adcuboid2
#SBATCH --partition=P-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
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
mpirun -np 8 hostname | sort -u > "$root/logs/adcuboid2-hosts.txt"
test "$(wc -l < "$root/logs/adcuboid2-hosts.txt")" -eq 2
for name in native lis-fgmres lis-bicgstab lis-orthomin; do mkdir -p "$root/run-adcuboid2-$name"; done
mpirun -np 8 "$root/native-cuboid-athena" -i "$root/incoming/wor199-adaptive-3d-cuboid-v2-input" -d "$root/run-adcuboid2-native" nrfld/linear_solver=fgmres > "$root/logs/adcuboid2-native.log" 2>&1
mpirun -np 8 "$root/lis-cuboid-athena" -i "$root/incoming/wor199-adaptive-3d-cuboid-v2-input" -d "$root/run-adcuboid2-lis-fgmres" nrfld/linear_solver=lis_user nrfld/lis_method=fgmres nrfld/lis_preconditioner=mg_vcycle nrfld/lis_allow_adaptive_amr=true > "$root/logs/adcuboid2-lis-fgmres.log" 2>&1
mpirun -np 8 "$root/lis-cuboid-athena" -i "$root/incoming/wor199-adaptive-3d-cuboid-v2-input" -d "$root/run-adcuboid2-lis-bicgstab" nrfld/linear_solver=lis_user nrfld/lis_method=bicgstab nrfld/lis_preconditioner=none nrfld/lis_allow_adaptive_amr=true > "$root/logs/adcuboid2-lis-bicgstab.log" 2>&1
mpirun -np 8 "$root/lis-cuboid-athena" -i "$root/incoming/wor199-adaptive-3d-cuboid-v2-input" -d "$root/run-adcuboid2-lis-orthomin" nrfld/linear_solver=lis_user nrfld/lis_method=orthomin nrfld/lis_preconditioner=none nrfld/lis_allow_adaptive_amr=true > "$root/logs/adcuboid2-lis-orthomin.log" 2>&1
for name in native lis-fgmres lis-bicgstab lis-orthomin; do
  grep -q "Terminating on cycle limit" "$root/logs/adcuboid2-$name.log"
  test -f "$root/run-adcuboid2-$name/nrfld_diff_amr_interface.fields.00007.athdf"
done
printf 'COMPLETED adaptive central cuboid 3d 8rank 2node\n'
