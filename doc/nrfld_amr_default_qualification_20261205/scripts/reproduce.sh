#!/usr/bin/env bash
set -euo pipefail

case_name=${1:?usage: reproduce.sh CASE OUTPUT_DIRECTORY [RANKS]}
output_dir=${2:?usage: reproduce.sh CASE OUTPUT_DIRECTORY [RANKS]}
ranks=${3:-4}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
input="$repo/doc/nrfld_amr_default_qualification_20261205/artifacts/$case_name/input.used"
test -f "$input"

case "$case_name" in
  closed_box_amr|closed_box_12rank|closed_box_final_source|closed_box_legacy)
    config=(--prob=nrfld_advect_radiation_pulse -nrmgfld -hdf5 -mpi)
    ;;
  protostar_table_30cycle)
    config=(--prob=protostellar_core_fld --coord=cartesian --eos=general/eos_table
      -b --grav=mg -nrmgfld --flux=hlld_fld --nscalars=1 -hdf5 -mpi)
    ;;
  *)
    echo "Use the configure command recorded in $input for this case." >&2
    exit 2
    ;;
esac

(cd "$repo" && python3 configure.py "${config[@]}" && make -j12)
mkdir -p "$output_dir"
output_dir=$(cd "$output_dir" && pwd)
cp "$input" "$output_dir/input.used"
sha256sum "$repo/bin/athena" > "$output_dir/binary.sha256"
git -C "$repo" rev-parse HEAD > "$output_dir/source_sha.txt"
case "$case_name" in
  closed_box_legacy)
    export ATHENA_NRFLD_LEGACY_INTERFACE=1
    ;;
  protostar_table_30cycle)
    export ATHENA_WOR92_INEXACT_STAGNATION_RATIO=0.9
    export ATHENA_WOR92_INEXACT_TRUE_CAP=1e-7
    ;;
esac
(cd "$output_dir" && mpirun --oversubscribe -np "$ranks" "$repo/bin/athena" -i input.used > run.log 2>&1)
tail -n 12 "$output_dir/run.log"
