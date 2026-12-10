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
export WOR216_SOURCE_COMMIT=d9331f38614f123f88246ac4919e6206c7170ecb
export WOR216_SRC_TREE=5845c84a1ec42680a3df930ef2ad202994a5846b
root=/work/mizutaniks/wor216_rotation_20261210
cd "$root/source"
if [[ -z "${ROTATION_LIST:-}" ]]; then
  : "${ROTATION_MANIFEST_DIR:?set ROTATION_MANIFEST_DIR or ROTATION_LIST}"
  printf -v batch_index '%02d' "${SLURM_ARRAY_TASK_ID:?array task required}"
  ROTATION_LIST="$ROTATION_MANIFEST_DIR/n${ROTATION_N:-64}_low_all_${batch_index}.txt"
fi
while IFS='|' read -r mode normal n kind block ranks ledger lengths; do
  [[ -z "$mode" || "$mode" == \#* ]] && continue
  IFS=_ read -r n1 n2 n3 <<< "$mode"
  IFS=_ read -r l1 l2 l3 <<< "$lengths"
  length_tag="${lengths//./p}"
  name="m${n1}_${n2}_${n3}_l${length_tag}_s${normal}_n${n}_${kind}"
  out="$root/low_runs/$name"
  if [[ -f "$out/command.json" ]] && grep -q '"returncode": 0' "$out/command.json"; then
    echo "REUSE $name"
    continue
  fi
  if [[ -e "$out" ]]; then
    echo "PRESERVE incomplete run $out; retry with a distinct output name" >&2
    name="${name}_retry1"
    out="$root/low_runs/$name"
    if [[ -e "$out" ]]; then
      if [[ -f "$out/command.json" ]] && grep -q '"returncode": 0' "$out/command.json"; then
        echo "REUSE $name"
        continue
      fi
      echo "ERROR retry output already exists $out" >&2
      exit 1
    fi
  fi
  extra=()
  if [[ "$ledger" == 1 ]]; then extra+=(--subface-ledger); fi
  echo "RUN $name $(date -u +%FT%TZ)"
  python3 tst/nrfld_validation/wor216_oblique_20261210/run_rotation.py \
    --mode "$n1" "$n2" "$n3" --normal "$normal" \
    --lengths "$l1" "$l2" "$l3" \
    --n "$n" --kind "$kind" --block-size "$block" \
    --ranks "$ranks" --binary bin/athena --out "$out" "${extra[@]}" </dev/null
  echo "DONE $name $(date -u +%FT%TZ)"
done < "$ROTATION_LIST"
