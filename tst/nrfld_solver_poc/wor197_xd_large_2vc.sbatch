#!/usr/bin/env bash
#SBATCH --job-name=wor199_large_2vc
#SBATCH --partition=P-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:04:00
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
printf '4d7aad646fbadd9dc3d565381932e728a4c24d6b9e8e9da970322d0efe178776  incoming/athinput.wor197_cuboid_large_2vc\nd7987c7bce3071efdc1e6874341ed8c07bd31a318f53bba20abe5b5fb4942833  lis-cuboid-athena\n' | sha256sum -c -
run="$root/run-large-pc-mg_rb_2vc_corrected"
mkdir -p "$run"
WOR199_PC_OUT="$run" timeout 120s mpirun -np 8 bash -c \
  'exec /usr/bin/time -f "%e,%U,%S,%M" -o "$WOR199_PC_OUT/rank_${PMI_RANK:-${PMIX_RANK:-${SLURM_PROCID:-missing}}}.time" "$@"' \
  bash "$root/lis-cuboid-athena" -i "$root/incoming/athinput.wor197_cuboid_large_2vc" \
  -d "$run" output2/dcycle=6 nrfld/linear_solver=lis_user \
  nrfld/lis_method=fgmres nrfld/lis_preconditioner=mg_vcycle \
  nrfld/lis_allow_adaptive_amr=true \
  > "$root/logs/large-pc-mg_rb_2vc_corrected.log" 2>&1
grep -q 'Terminating on cycle limit' "$root/logs/large-pc-mg_rb_2vc_corrected.log"
test "$(find "$run" -maxdepth 1 -name 'rank_*.time' | wc -l)" -eq 8
printf 'COMPLETED large 2 V-cycle correction\n'
