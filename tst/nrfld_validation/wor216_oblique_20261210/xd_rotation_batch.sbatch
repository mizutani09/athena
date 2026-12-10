#!/usr/bin/env bash
#SBATCH --job-name=wor216_rotation_batch
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_rotation_20261210/logs/batch_%j.log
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
: "${ROTATION_LIST:?set ROTATION_LIST to an absolute manifest path}"
while IFS='|' read -r mode normal n kind block ranks ledger lengths; do
  [[ -z "$mode" || "$mode" == \#* ]] && continue
  IFS=_ read -r n1 n2 n3 <<< "$mode"
  IFS=_ read -r l1 l2 l3 <<< "$lengths"
  name="m${n1}_${n2}_${n3}_s${normal}_n${n}_${kind}"
  out="$root/low_runs/$name"
  if [[ -f "$out/command.json" ]] && grep -q '"returncode": 0' "$out/command.json"; then
    echo "REUSE $name"
    continue
  fi
  if [[ -e "$out" ]]; then
    echo "ERROR existing incomplete run $out" >&2
    exit 1
  fi
  extra=()
  if [[ "$ledger" == 1 ]]; then extra+=(--subface-ledger); fi
  echo "RUN $name $(date -u +%FT%TZ)"
  python3 tst/nrfld_validation/wor216_oblique_20261210/run_rotation.py \
    --mode "$n1" "$n2" "$n3" --normal "$normal" \
    --lengths "$l1" "$l2" "$l3" \
    --n "$n" --kind "$kind" --block-size "$block" \
    --ranks "$ranks" --binary bin/athena --out "$out" "${extra[@]}"
  echo "DONE $name $(date -u +%FT%TZ)"
done < "$ROTATION_LIST"
