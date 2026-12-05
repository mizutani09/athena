#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="${1:?usage: reproduce_regrid.sh RUN_ROOT [NRANKS]}"
nranks="${2:-4}"
test -x "$repo_root/bin/athena"
mkdir -p "$run_root/restart_seed" "$run_root/restart_refine"
cp "$repo_root/doc/wor206_amr_qualification_20261205/inputs/restart_seed.input" \
   "$run_root/restart_seed/input.used"

cd "$run_root/restart_seed"
env -u ATHENA_NRFLD_LEGACY_INTERFACE \
    -u ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION \
    mpiexec -n "$nranks" "$repo_root/bin/athena" -i input.used > run.log 2>&1
cp wor206_restart_seed.final.rst "$run_root/restart_refine/seed.rst"

cd "$run_root/restart_refine"
env -u ATHENA_NRFLD_LEGACY_INTERFACE \
    -u ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION \
    mpiexec -n "$nranks" "$repo_root/bin/athena" -r seed.rst \
    problem/amr_grad_factor=0.4 time/tlim=1e-8 time/nlim=12 \
    output5/dt=1e-9 > run.log 2>&1
