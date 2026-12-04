#!/usr/bin/env bash
#SBATCH --job-name=wor199_lis_cuboid2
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
printf '02ee039f6b19714bab831d0c13e695955a42a51cf7540762043d788b0672a3c2  incoming/wor199-static-3d-cuboid-v2-input\n114473a333f0ff590b7a1904f72a8ba09e76940bcd5eabca86f1e1e14425ca85  native-athena\neaa3c9dfd1531f4b971051762e7e717d0a5713dec5e5a7017ee35f094a93565a  lis-athena\n' | sha256sum -c -
mpirun -np 8 hostname | sort -u > "$root/logs/cuboid2-hosts.txt"
test "$(wc -l < "$root/logs/cuboid2-hosts.txt")" -eq 2
mkdir -p run-cuboid2-native run-cuboid2-lis
mpirun -np 8 "$root/native-athena" -i "$root/incoming/wor199-static-3d-cuboid-v2-input" -d "$root/run-cuboid2-native" nrfld/linear_solver=fgmres > "$root/logs/cuboid2-native.log" 2>&1
mpirun -np 8 "$root/lis-athena" -i "$root/incoming/wor199-static-3d-cuboid-v2-input" -d "$root/run-cuboid2-lis" nrfld/linear_solver=lis_user nrfld/lis_method=fgmres nrfld/lis_preconditioner=mg_vcycle nrfld/lis_allow_static_amr=true > "$root/logs/cuboid2-lis.log" 2>&1
for name in native lis; do
  grep -q "Terminating on cycle limit" "$root/logs/cuboid2-$name.log"
  test -f "$root/run-cuboid2-$name/nrfld_diff_amr_interface.fields.00005.athdf"
done
printf 'COMPLETED static cuboid 3d 8rank 2node\n'
