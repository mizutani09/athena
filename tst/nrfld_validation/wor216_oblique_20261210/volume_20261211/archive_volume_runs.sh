#!/usr/bin/env bash
# Archive completed runs without modifying the raw output.
set -euo pipefail
root=/work/mizutaniks/wor216_volume_20261211
mkdir -p "$root/archives"
for dir in "$root"/runs/*; do
  [[ -d "$dir" && -f "$dir/command.json" ]] || continue
  grep -q '"returncode": 0' "$dir/command.json" || continue
  name=${dir##*/}
  archive="$root/archives/${name}.tar.gz"
  [[ -e "$archive" ]] && continue
  partial="${archive}.partial.$$"
  tar -C "$root/runs" -cf - "$name" | pigz -1 > "$partial"
  mv "$partial" "$archive"
  echo "$name $(stat -c%s "$archive")"
done
