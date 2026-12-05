#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case_name="${1:?usage: reproduce.sh CASE RUN_ROOT [NRANKS]}"
run_root="${2:?usage: reproduce.sh CASE RUN_ROOT [NRANKS]}"
nranks="${3:-4}"
case "$case_name" in
  paper_amr|paper_uniform|static50|uniform100|static25) ;;
  *) echo "Unknown case: $case_name" >&2; exit 2 ;;
esac

input="$repo_root/doc/wor206_amr_qualification_20261205/inputs/$case_name.input"
test -f "$input"
test -x "$repo_root/bin/athena"
mkdir -p "$run_root/$case_name"
cp "$input" "$run_root/$case_name/input.used"
sha256sum "$repo_root/bin/athena" > "$run_root/$case_name/binary.sha256"
cd "$run_root/$case_name"
env -u ATHENA_NRFLD_LEGACY_INTERFACE \
    -u ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE \
    -u ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION \
    mpiexec -n "$nranks" "$repo_root/bin/athena" -i input.used > run.log 2>&1
