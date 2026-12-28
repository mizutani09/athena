#!/usr/bin/env bash
# Controlled variations of the first implicit solve in WOR-238 stress runs.
set -uo pipefail
base=$(cd "$(dirname "$0")" && pwd)
export WOR238_STRESS_NX1=64 WOR238_STRESS_NX2=32 WOR238_STRESS_NX3=32
export WOR238_STRESS_METHODS=D WOR238_STRESS_TLIM=0.0001
mkdir -p "$base/solver_isolation"
printf 'probe,case,exit_code,fatal,newton_failed,completed\n' > "$base/solver_isolation_status.csv"
for spec in \
    'baseline thin_face_01 2.5 0.02 mg_vcycle 200 20 false' \
    'uniform_er thin_face_01 0 0.02 mg_vcycle 200 20 false' \
    'uniform_thin sharp 2.5 0.002 mg_vcycle 200 20 false' \
    'jacobi thin_face_01 2.5 0.02 jacobi 500 50 false' \
    'none thin_face_01 2.5 0.02 none 500 50 false' \
    'restart20_500 thin_face_01 2.5 0.02 mg_vcycle 500 20 false' \
    'restart50_200 thin_face_01 2.5 0.02 mg_vcycle 200 50 false' \
    'mg_more thin_face_01 2.5 0.02 mg_vcycle 500 50 false' \
    'linearity thin_face_01 2.5 0.02 mg_vcycle 200 20 true'; do
  read -r probe selected amp opacity pc maxiter restart check <<< "$spec"
  if [[ -n "${WOR238_ISOLATION_ONLY:-}" &&
        " $WOR238_ISOLATION_ONLY " != *" $probe "* ]]; then
    continue
  fi
  root="$base/solver_isolation/$probe"
  WOR238_STRESS_ONLY="$selected" \
    WOR238_STRESS_AMPLITUDE="$amp" \
    WOR238_STRESS_OPACITY="$opacity" \
    WOR238_STRESS_PRECONDITIONER="$pc" \
    WOR238_STRESS_MAX_ITERATIONS="$maxiter" \
    WOR238_STRESS_RESTART="$restart" \
    WOR238_STRESS_LINEARITY_CHECK="$check" \
    bash "$base/run_stress_local.sh" "$root" > "$root.stdout" 2>&1
  tail -n +2 "$root/status.csv" | while IFS=, read -r case method code fatal failed done; do
    printf '%s,%s,%s,%s,%s,%s\n' "$probe" "$case" "$code" "$fatal" "$failed" "$done" \
      >> "$base/solver_isolation_status.csv"
    printf '%s %s exit=%s completed=%s\n' "$probe" "$method" "$code" "$done"
  done
done
