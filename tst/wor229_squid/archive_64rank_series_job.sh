#!/bin/bash
# Run from the SQUID stage root after a job exits.
set -euo pipefail
kind=${1:?full or probe}
nodes=${2:?node count}
id=${3:?numeric job ID}
case "$kind" in
  full) job="series64_n${nodes}_0:${id}.sqd"; archive="series64_n${nodes}_${id}_raw.tar.gz" ;;
  probe) job="series64_probe_n${nodes}_0:${id}.sqd"; archive="series64_probe_n${nodes}_${id}_raw.tar.gz" ;;
  *) exit 2 ;;
esac
test -d "$job"
test -f "$job/complete.txt"
if [[ ! -f "$archive" ]]; then
  tar czf "$archive.tmp" --exclude='*.athdf' --exclude='*.xdmf' "$job"
  mv "$archive.tmp" "$archive"
fi
sha256sum "$archive"
