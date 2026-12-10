#!/bin/bash
# Run from the SQUID stage root after, or while, repeated jobs finish.
set -euo pipefail
list=repeat_full76_submit_20261211.txt
test -f "$list"
while read -r rep node_label literal jobid _; do
  nodes=${node_label#nodes=}
  id=${jobid%.sqd}
  job="full76_n${nodes}_0:${id}.sqd"
  archive="full76_n${nodes}_${id}_raw.tar.gz"
  if [[ -f "$job/complete.txt" && ! -f "$archive" ]]; then
    test "$(cat "$job/complete.txt")" = PASS
    tar czf "$archive.tmp" --exclude='*.athdf' --exclude='*.xdmf' "$job"
    mv "$archive.tmp" "$archive"
    sha256sum "$archive"
  fi
done < "$list"
