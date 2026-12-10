#!/usr/bin/env bash
#SBATCH --job-name=wor216_rotation
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_rotation_20261210/logs/matrix_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export WOR216_SOURCE_COMMIT=d16e552d2467ab15e9829de71db15ea39003ce8d
export WOR216_SRC_TREE=fccd19c4d742fbb5b4fdd59193ebac90771bf448
root=/work/mizutaniks/wor216_rotation_20261210
cd "$root/source"
: "${ROTATION_MODE:?set ROTATION_MODE, e.g. 7_4_0}"
: "${ROTATION_NORMAL:?set ROTATION_NORMAL to 1/2/3}"
: "${ROTATION_N:?set ROTATION_N to 32/64/128}"
: "${ROTATION_KIND:?set ROTATION_KIND to uniform/smr_on/smr_off}"
IFS=_ read -r n1 n2 n3 <<< "$ROTATION_MODE"
name="m${n1}_${n2}_${n3}_s${ROTATION_NORMAL}_n${ROTATION_N}_${ROTATION_KIND}${ROTATION_SUFFIX:-}"
out="$root/runs/$name"
echo "RUN $name $(date -u +%FT%TZ)"
python3 tst/nrfld_validation/wor216_oblique_20261210/run_rotation.py \
  --mode "$n1" "$n2" "$n3" --normal "$ROTATION_NORMAL" \
  --n "$ROTATION_N" --kind "$ROTATION_KIND" \
  --block-size "${ROTATION_BLOCK_SIZE:-8}" \
  --ranks "${ROTATION_RANKS:-16}" --binary bin/athena --out "$out" \
  ${ROTATION_SUBFACE_LEDGER:+--subface-ledger}
echo "COMPLETED $name $(date -u +%FT%TZ)"
