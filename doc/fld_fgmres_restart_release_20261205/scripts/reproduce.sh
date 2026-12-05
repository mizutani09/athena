#!/usr/bin/env bash
set -euo pipefail

case_name=${1:?usage: reproduce.sh CASE OUTPUT_DIRECTORY [RANKS]}
output_dir=${2:?usage: reproduce.sh CASE OUTPUT_DIRECTORY [RANKS]}
rank_default=4
if [[ "$case_name" == *30cycle ]]; then rank_default=12; fi
ranks=${3:-$rank_default}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
input="$repo/doc/fld_fgmres_restart_release_20261205/artifacts/$case_name/input.used"
test -f "$input"

(cd "$repo" && python3 configure.py --prob=protostellar_core_fld \
  --coord=cartesian --eos=general/eos_table -b --grav=mg -nrmgfld \
  --flux=hlld_fld --nscalars=1 -hdf5 -mpi && make -j12)
mkdir -p "$output_dir"
output_dir=$(cd "$output_dir" && pwd)
cp "$input" "$output_dir/input.used"
sha256sum "$repo/bin/athena" > "$output_dir/binary.sha256"
git -C "$repo" rev-parse HEAD > "$output_dir/source_sha.txt"

# This sweep excludes the experimental WOR-92 inexact environment override.
unset ATHENA_WOR92_INEXACT_STAGNATION_RATIO ATHENA_WOR92_INEXACT_TRUE_CAP
if (cd "$output_dir" && mpirun --oversubscribe -np "$ranks" \
  "$repo/bin/athena" -i input.used > run.log 2>&1); then
  printf 'exit_status=0\n' > "$output_dir/exit_status.txt"
else
  status=$?
  printf 'exit_status=%s\n' "$status" > "$output_dir/exit_status.txt"
fi
tail -n 12 "$output_dir/run.log"
