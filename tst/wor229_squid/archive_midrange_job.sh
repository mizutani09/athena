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
{
  printf 'remote_job=%s\n' "$PWD/$job"
  printf 'placement_files='; find "$job" -maxdepth 1 -name 'placement_*.txt' | wc -l
  printf 'performance_json_files='; find "$job" -maxdepth 1 -name 'performance_rank*.json' | wc -l
  printf 'individual per-rank files remain at remote_job; this archive contains the receipt and rank-0 sample\n'
} > "$job/archive_manifest.txt"
files=()
for name in start.txt end.txt complete.txt exit_status.txt layout.txt modules.txt \
            compiler.txt mpi_wrapper.txt nodefile.txt input_binary.sha256 \
            stdout.log stderr.log qstat_at_cancel.txt archive_manifest.txt \
            placement_0.txt performance_rank0.json final_weak64.hst; do
  [[ -f "$job/$name" ]] && files+=("$job/$name")
done
if [[ ! -f "$archive" ]]; then
  tar czf "$archive.tmp" "${files[@]}"
  mv "$archive.tmp" "$archive"
fi
sha256sum "$archive"
