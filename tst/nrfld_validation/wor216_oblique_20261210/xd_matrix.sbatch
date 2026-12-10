#!/usr/bin/env bash
#SBATCH --job-name=wor216_oblique
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_oblique_20261210/logs/matrix_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
root=/work/mizutaniks/wor216_oblique_20261210
cd "$root/source"
test -x bin/athena
: "${MATRIX_CASE:?set MATRIX_CASE}"
: "${MATRIX_N:?set MATRIX_N}"
if [[ -n "${MATRIX_KIND:-}" ]]; then
  kinds=("$MATRIX_KIND")
else
  kinds=(uniform smr_on smr_off)
fi
for kind in "${kinds[@]}"; do
  out="$root/runs/${MATRIX_CASE}_n${MATRIX_N}_${kind}${MATRIX_SUFFIX:-}"
  echo "RUN $MATRIX_CASE $MATRIX_N $kind $(date -u +%FT%TZ)"
  python3 tst/nrfld_validation/wor216_oblique_20261210/run_oblique.py \
    --case "$MATRIX_CASE" --n "$MATRIX_N" --kind "$kind" \
    --block-size "${MATRIX_BLOCK_SIZE:-8}" \
    --ranks "${MATRIX_RANKS:-16}" --binary bin/athena --out "$out"
done
echo "COMPLETED $MATRIX_CASE $MATRIX_N $(date -u +%FT%TZ)"
