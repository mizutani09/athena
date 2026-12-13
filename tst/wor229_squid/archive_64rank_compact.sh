#!/bin/bash
# Run from the SQUID stage root. Retain all per-rank raw files here; transfer compact receipts.
set -euo pipefail
kind=${1:?full, trio, probe128 or probe65}
nodes=${2:?node count}
id=${3:?numeric job ID}
case "$kind" in
  full) job="series64_n${nodes}_0:${id}.sqd"; archive="series64_n${nodes}_${id}_receipt.tar.gz" ;;
  trio) job="trio64_n${nodes}_0:${id}.sqd"; archive="trio64_n${nodes}_${id}_receipt.tar.gz" ;;
  probe128) job="series64_probe_n128_0:${id}.sqd"; archive="series64_probe_n128_${id}_receipt.tar.gz" ;;
  probe65) job="probe_64rank_n65_0:${id}.sqd"; archive="series64_probe_n65_${id}_receipt.tar.gz" ;;
  *) exit 2 ;;
esac
test -f "$job/complete.txt"
if [[ -f "$archive" ]]; then
  sha256sum "$archive"
  exit 0
fi
{
  printf 'remote_job=%s/%s\n' "$PWD" "$job"
  for variant in hd mhd mhd_fld; do
    if [[ -d "$job/$variant" ]]; then
      printf '%s placement_files=' "$variant"
      find "$job/$variant" -maxdepth 1 -name 'placement_*.txt' | wc -l
      printf '%s performance_files=' "$variant"
      find "$job/$variant" -maxdepth 1 -name 'performance_rank*.json' | wc -l
      printf '%s resource_files=' "$variant"
      find "$job/$variant" -maxdepth 1 -name 'resources_*.txt' | wc -l
    fi
  done
  if [[ "$kind" != full && "$kind" != trio ]]; then
    printf 'placement_files='; find "$job" -maxdepth 1 -name 'placement_*.txt' | wc -l
    printf 'performance_files='; find "$job" -maxdepth 1 -name 'performance_rank*.json' | wc -l
  fi
  printf 'all per-rank raw files remain in remote_job\n'
} > "$job/archive_manifest.txt"
files=()
for name in start.txt end.txt complete.txt exit_status.txt layout.txt modules.txt \
            compiler.txt mpi_wrapper.txt nodefile.txt input_binary.sha256 \
            qstat_end.txt stdout.log stderr.log archive_manifest.txt \
            placement_0.txt performance_rank0.json final_weak64.hst; do
  [[ -f "$job/$name" ]] && files+=("$job/$name")
done
if [[ "$kind" == full || "$kind" == trio ]]; then
  for variant in hd mhd mhd_fld; do
    for name in start.txt end.txt exit_status.txt qstat_end.txt stdout.log stderr.log \
                outputs.sha256 placement_0.txt performance_rank0.json \
                resources_0.txt final_weak64.hst; do
      [[ -f "$job/$variant/$name" ]] && files+=("$job/$variant/$name")
    done
  done
fi
if [[ ! -f "$archive" ]]; then
  tar czf "$archive.tmp" "${files[@]}"
  mv "$archive.tmp" "$archive"
fi
sha256sum "$archive"
