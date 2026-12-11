#!/bin/bash
# Run from SQUID stage root after a probe exits.
set -euo pipefail
nodes=${1:?64 or 128}
id=${2:?numeric job ID}
job="mpi_stage_probe_n${nodes}_0:${id}.sqd"
archive="mpi_stage_probe_n${nodes}_${id}_raw.tar.gz"
test -f "$job/complete.txt"
files=("$job")
for script in "run_mpi_stage_probe_n${nodes}.pbs" "run_mpi_stage_probe_adjust_n${nodes}.pbs"; do
  for suffix in o e; do
    log="${script}.${suffix}${id}"
    [[ -f "$log" ]] && files+=("$log")
  done
done
if [[ ! -f "$archive" ]]; then
  tar czf "$archive.tmp" "${files[@]}"
  mv "$archive.tmp" "$archive"
fi
sha256sum "$archive"
