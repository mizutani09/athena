#!/usr/bin/env bash
#SBATCH --job-name=wor199_lis_adapt2n
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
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
printf '57144c2e798bc1944284dc4522eb90f28af9e5c5bacde42017502cc08bd2873e  incoming/wor199-dynamic-3d-input\n114473a333f0ff590b7a1904f72a8ba09e76940bcd5eabca86f1e1e14425ca85  native-athena\neaa3c9dfd1531f4b971051762e7e717d0a5713dec5e5a7017ee35f094a93565a  lis-athena\n' | sha256sum -c -
mpirun -np 8 hostname | sort -u > "$root/logs/adapt-2node-hosts.txt"
test "$(wc -l < "$root/logs/adapt-2node-hosts.txt")" -eq 2
mkdir -p run-adapt-2node-native run-adapt-2node-lis
mpirun -np 8 "$root/native-athena" -i "$root/incoming/wor199-dynamic-3d-input" -d "$root/run-adapt-2node-native" nrfld/linear_solver=fgmres > "$root/logs/adapt-2node-native.log" 2>&1
mpirun -np 8 "$root/lis-athena" -i "$root/incoming/wor199-dynamic-3d-input" -d "$root/run-adapt-2node-lis" nrfld/linear_solver=lis_user nrfld/lis_method=fgmres nrfld/lis_preconditioner=mg_vcycle nrfld/lis_allow_static_amr=true nrfld/lis_allow_adaptive_amr=true > "$root/logs/adapt-2node-lis.log" 2>&1
for name in native lis; do
  grep -q "Terminating on cycle limit" "$root/logs/adapt-2node-$name.log"
  test -f "$root/run-adapt-2node-$name/nrfld_diff_amr_interface.fields.00007.athdf"
done
printf 'COMPLETED adaptive3d 8rank 2node\n'
