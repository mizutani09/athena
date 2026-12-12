#!/bin/bash
# Run at the SQUID stage root after a MHD-only repeat job finishes.
set -euo pipefail
nodes=${1:?node count}
id=${2:?numeric job ID}
job="mhd64_repeat_n${nodes}_0:${id}.sqd"
archive="mhd64_repeat_n${nodes}_${id}_receipt.tar.gz"
test -f "$job/complete.txt"
if [[ -f "$archive" ]]; then
  sha256sum "$archive"
  exit 0
fi
{
  printf 'remote_job=%s/%s\n' "$PWD" "$job"
  printf 'placement_files='; find "$job" -maxdepth 1 -name 'placement_*.txt' | wc -l
  printf 'performance_files='; find "$job" -maxdepth 1 -name 'performance_rank*.json' | wc -l
  printf 'resource_files='; find "$job" -maxdepth 1 -name 'resources_*.txt' | wc -l
  printf 'all per-rank raw files remain in remote_job\n'
} > "$job/archive_manifest.txt"
files=()
for name in start.txt end.txt complete.txt exit_status.txt counts.txt layout.txt \
            modules.txt compiler.txt mpi_wrapper.txt nodefile.txt input_binary.sha256 \
            qstat_end.txt stdout.log stderr.log archive_manifest.txt outputs.sha256 \
            placement_0.txt resources_0.txt performance_rank0.json final_weak64.hst; do
  [[ -f "$job/$name" ]] && files+=("$job/$name")
done
if [[ ! -f "$archive" ]]; then
  tar czf "$archive.tmp" "${files[@]}"
  mv "$archive.tmp" "$archive"
fi
sha256sum "$archive"
