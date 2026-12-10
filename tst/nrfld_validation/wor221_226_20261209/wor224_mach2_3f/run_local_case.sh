#!/usr/bin/env bash
# Run one isolated Mach-2 xorder=3/3f case with the identical overlay binary.
set -euo pipefail
case_name=${1:?case: control_n256_retry1, full_n512, control_n512}
source_root=/home/kosuke/simulation/athena_wor224_mach2_3f_20261210
run_root=/home/kosuke/simulation/wor224_mach2_3f_runs_20261210
analysis_root=$source_root/tst/nrfld_validation/wor221_226_20261209
binary=$source_root/bin/athena
case "$case_name" in
  control_n256_retry1)
    input=$analysis_root/wor224_mach2_full_inputs/wor224_mach2_n256_ppm.input ;;
  full_n512)
    input=$analysis_root/wor224_mach2_3f/inputs/n512_3f_full.input ;;
  control_n512)
    input=$analysis_root/wor224_mach2_short_inputs/wor224_mach2_n512_ppm.input ;;
  *) echo "Unknown case $case_name" >&2; exit 2 ;;
esac
run=$run_root/$case_name
if [[ -e "$run" ]]; then
  echo "Refusing to overwrite $run" >&2
  exit 3
fi
mkdir -p "$run/output"
cp "$input" "$run/input.used"
sha256sum "$run/input.used" > "$run/input.sha256"
actual_binary_sha=$(sha256sum "$binary" | awk '{print $1}')
if [[ "$actual_binary_sha" != 938c094c41b3de07216aace0a6a285b6f6e7d4a52170775b242ff5e9ad2c90c2 ]]; then
  echo "Binary SHA mismatch" >&2
  exit 4
fi
sha256sum "$binary" > "$run/binary.sha256"
git -C "$source_root" rev-parse HEAD HEAD:src > "$run/source.txt"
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
