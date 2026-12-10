#!/usr/bin/env bash
# Sequential suite; do not compete for the same local CPU resources.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
for case_name in control_n256_retry1 full_n512 control_n512; do
  bash "$here/run_local_case.sh" "$case_name"
done
