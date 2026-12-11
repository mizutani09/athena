#!/usr/bin/env bash
# Corner/edge 12-step comparison for the opt-in cubic normal stencil.
#SBATCH --job-name=wor216_cubic_box_main
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/cubic_box_main_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_ENERGY_LEDGER=1
export ATHENA_NRFLD_INTERFACE_LEDGER=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/highR_box_main_20261212"
binary="$study/source_cubic_20261212/bin/athena"
mkdir -p "$root"
sha256sum "$binary" "$root/input.base" > "$root/hashes.txt"
printf '%s\n' 'source=4f45ccfd834e88465ab25fb0c562023504a4f56e' \
  'src_tree=4b44050a8fb2ff951770d36901b95a92c82e7b55' >> "$root/hashes.txt"
status=0
for mode in current cubic; do
  out="$root/$mode"
  mkdir -p "$out"
  cp "$root/input.base" "$out/input.used"
  unset ATHENA_WOR216_CUBIC_NORMAL
  if [[ "$mode" == cubic ]]; then export ATHENA_WOR216_CUBIC_NORMAL=1; fi
  if mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
      "$binary" -i "$out/input.used" -d "$out" >"$out/run.log" 2>&1; then
    echo 'returncode=0' > "$out/status.txt"
  else
    rc=$?
    echo "returncode=$rc" > "$out/status.txt"
    status=1
  fi
done
exit "$status"
