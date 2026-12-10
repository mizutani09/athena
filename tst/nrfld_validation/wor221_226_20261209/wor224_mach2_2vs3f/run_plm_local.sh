#!/usr/bin/env bash
# Matched xorder=2 controls using the exact binary of the completed 3f cases.
set -euo pipefail
n=${1:?Expected 256 or 512}
case "$n" in
  256) input_name=wor224_mach2_full_inputs/wor224_mach2_n256_plm.input ;;
  512) input_name=wor224_mach2_short_inputs/wor224_mach2_n512_plm.input ;;
  *) echo "Unsupported N=$n" >&2; exit 2 ;;
esac
source_root=/home/kosuke/simulation/athena_wor224_mach2_2vs3f_20261210
binary=/home/kosuke/simulation/athena_wor224_mach2_3f_20261210/bin/athena
analysis_root=$source_root/tst/nrfld_validation/wor221_226_20261209
run_root=/home/kosuke/simulation/wor224_mach2_2vs3f_runs_20261210
run=$run_root/n${n}_xorder2
if [[ -e "$run" ]]; then
  echo "Refusing to overwrite $run" >&2
  exit 3
fi
expected_sha=938c094c41b3de07216aace0a6a285b6f6e7d4a52170775b242ff5e9ad2c90c2
actual_sha=$(sha256sum "$binary" | awk '{print $1}')
if [[ "$actual_sha" != "$expected_sha" ]]; then
  echo "Binary SHA mismatch" >&2
  exit 4
fi
if [[ $(git -C "$source_root" rev-parse HEAD:src) != e422a2b834c3f7b4c62900a2f9540a0d41bf6350 ]]; then
  echo "Source tree mismatch" >&2
  exit 5
fi
mkdir -p "$run/output"
cp "$analysis_root/$input_name" "$run/input.used"
sha256sum "$run/input.used" > "$run/input.sha256"
sha256sum "$binary" > "$run/binary.sha256"
git -C "$source_root" rev-parse HEAD HEAD:src > "$run/source.txt"
printf '%s\n' 'Binary built at afe653f3c7a3fed34e61d21d9f593b53d7110cc8 from the same src tree.' > "$run/build_source_note.txt"
date -Ins > "$run/start.txt"
cd "$run"
set +e
/usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
  -i input.used -d output > stdout.log 2> stderr.log
status=$?
set -e
echo "$status" > exit_code.txt
if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi
grep -q 'Terminating on time limit' stdout.log
find output -maxdepth 1 -name '*.uov_x.00001.athdf' -type f | grep -q .
date -Ins > complete.txt
