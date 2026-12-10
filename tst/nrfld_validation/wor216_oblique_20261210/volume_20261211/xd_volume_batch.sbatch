#!/usr/bin/env bash
#SBATCH --job-name=wor216_volume
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_volume_20261211/logs/batch_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export WOR216_SOURCE_COMMIT=d9331f38614f123f88246ac4919e6206c7170ecb
export WOR216_SRC_TREE=5845c84a1ec42680a3df930ef2ad202994a5846b
source_root=/work/mizutaniks/wor216_rotation_20261210/source
volume_root=/work/mizutaniks/wor216_volume_20261211
if [[ -z "${VOLUME_LIST:-}" ]]; then
  : "${VOLUME_MANIFEST_DIR:?set VOLUME_MANIFEST_DIR or VOLUME_LIST}"
  printf -v index '%02d' "${SLURM_ARRAY_TASK_ID:?array task required}"
  VOLUME_LIST="$VOLUME_MANIFEST_DIR/n64_volume_all_${index}.txt"
fi
mkdir -p "$volume_root/runs"
cd "$source_root"
while IFS='|' read -r mode normal n kind block ranks ledger lengths; do
  [[ -z "$mode" || "$mode" == \#* ]] && continue
  IFS=_ read -r n1 n2 n3 <<< "$mode"
  IFS=_ read -r l1 l2 l3 <<< "$lengths"
  length_tag="${lengths//./p}"
  base="m${n1}_${n2}_${n3}_l${length_tag}_s${normal}_n${n}_${kind}"
  name="$base"
  suffix=0
  while [[ -e "$volume_root/runs/$name" ]]; do
    if [[ -f "$volume_root/runs/$name/command.json" ]] \
       && grep -q '"returncode": 0' "$volume_root/runs/$name/command.json"; then
      echo "REUSE $name"
      continue 2
    fi
    suffix=$((suffix+1))
    name="${base}_retry${suffix}"
  done
  extra=()
  if [[ "$ledger" == 1 ]]; then extra+=(--subface-ledger); fi
  echo "RUN $name $(date -u +%FT%TZ)"
  python3 tst/nrfld_validation/wor216_oblique_20261210/run_rotation.py \
    --mode "$n1" "$n2" "$n3" --normal "$normal" \
    --lengths "$l1" "$l2" "$l3" \
    --n "$n" --kind "$kind" --block-size "$block" \
    --ranks "$ranks" --binary bin/athena \
    --out "$volume_root/runs/$name" "${extra[@]}" </dev/null
  echo "DONE $name $(date -u +%FT%TZ)"
done < "$VOLUME_LIST"
