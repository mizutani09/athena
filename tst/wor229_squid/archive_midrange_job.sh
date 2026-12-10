#!/bin/bash
# Run in the SQUID stage root after a probe or full job exits.
set -euo pipefail
kind=${1:?probe or full}
nodes=${2:?node count}
id=${3:?numeric job id}
case "$kind" in
  probe)
    job="full76_probe_n${nodes}_0:${id}.sqd"
    archive="midrange_probe_n${nodes}_${id}_raw.tar.gz"
    ;;
  full)
    job="full76_n${nodes}_0:${id}.sqd"
    archive="full76_n${nodes}_${id}_raw.tar.gz"
    ;;
  *) echo "expected probe or full" >&2; exit 2 ;;
esac
test -d "$job"
test -f "$job/start.txt"
if [[ ! -f "$archive" ]]; then
  tar czf "$archive.tmp" --exclude='*.athdf' --exclude='*.xdmf' "$job"
  mv "$archive.tmp" "$archive"
fi
sha256sum "$archive"
