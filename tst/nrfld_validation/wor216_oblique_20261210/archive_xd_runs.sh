#!/usr/bin/env bash
# Archive only completed, successful XD runs; never mutate raw job output.
set -euo pipefail
root=/work/mizutaniks/wor216_rotation_20261210
mkdir -p "$root/archives/low_runs"
for dir in "$root"/low_runs/*; do
  [[ -d "$dir" && -f "$dir/command.json" ]] || continue
  grep -q '"returncode": 0' "$dir/command.json" || continue
  name=${dir##*/}
  archive="$root/archives/low_runs/${name}.tar.gz"
  [[ -e "$archive" ]] && continue
  partial="${archive}.partial.$$"
  tar -C "$root/low_runs" -cf - "$name" | pigz -1 > "$partial"
  mv "$partial" "$archive"
  echo "$name $(stat -c%s "$archive")"
done
