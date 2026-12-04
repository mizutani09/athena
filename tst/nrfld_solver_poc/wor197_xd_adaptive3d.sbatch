#!/usr/bin/env bash
#SBATCH --job-name=wor199_lis_adapt3d
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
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
sha256sum -c incoming/checksums.sha256
printf '57144c2e798bc1944284dc4522eb90f28af9e5c5bacde42017502cc08bd2873e  incoming/wor199-dynamic-3d-input\n' | sha256sum -c -
printf '114473a333f0ff590b7a1904f72a8ba09e76940bcd5eabca86f1e1e14425ca85  native-athena\neaa3c9dfd1531f4b971051762e7e717d0a5713dec5e5a7017ee35f094a93565a  lis-athena\n' | sha256sum -c -
mkdir -p run-adapt-native run-adapt-lis-fgmres run-adapt-lis-bicgstab run-adapt-lis-orthomin
mpirun -np 8 "$root/native-athena" -i "$root/incoming/wor199-dynamic-3d-input" -d "$root/run-adapt-native" nrfld/linear_solver=fgmres > "$root/logs/adapt-native.log" 2>&1
mpirun -np 8 "$root/lis-athena" -i "$root/incoming/wor199-dynamic-3d-input" -d "$root/run-adapt-lis-fgmres" nrfld/linear_solver=lis_user nrfld/lis_method=fgmres nrfld/lis_preconditioner=mg_vcycle nrfld/lis_allow_static_amr=true nrfld/lis_allow_adaptive_amr=true > "$root/logs/adapt-lis-fgmres.log" 2>&1
mpirun -np 8 "$root/lis-athena" -i "$root/incoming/wor199-dynamic-3d-input" -d "$root/run-adapt-lis-bicgstab" nrfld/linear_solver=lis_user nrfld/lis_method=bicgstab nrfld/lis_preconditioner=none nrfld/lis_allow_static_amr=true nrfld/lis_allow_adaptive_amr=true > "$root/logs/adapt-lis-bicgstab.log" 2>&1
mpirun -np 8 "$root/lis-athena" -i "$root/incoming/wor199-dynamic-3d-input" -d "$root/run-adapt-lis-orthomin" nrfld/linear_solver=lis_user nrfld/lis_method=orthomin nrfld/lis_preconditioner=none nrfld/lis_allow_static_amr=true nrfld/lis_allow_adaptive_amr=true > "$root/logs/adapt-lis-orthomin.log" 2>&1
for name in native lis-fgmres lis-bicgstab lis-orthomin; do
  grep -q "Terminating on cycle limit" "$root/logs/adapt-$name.log"
  test -f "$root/run-adapt-$name/nrfld_diff_amr_interface.fields.00007.athdf"
done
printf 'COMPLETED adaptive3d 8rank\n'
