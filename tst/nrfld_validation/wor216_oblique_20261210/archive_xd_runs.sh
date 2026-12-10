#!/usr/bin/env bash
# Archive only completed, successful XD runs; never mutate raw job output.
set -euo pipefail
root=/work/mizutaniks/wor216_rotation_20261210
for family in low_runs low_pilots; do
mkdir -p "$root/archives/$family"
for dir in "$root"/"$family"/*; do
  [[ -d "$dir" && -f "$dir/command.json" ]] || continue
  grep -q '"returncode": 0' "$dir/command.json" || continue
  name=${dir##*/}
  archive="$root/archives/$family/${name}.tar.gz"
  [[ -e "$archive" ]] && continue
  partial="${archive}.partial.$$"
  tar -C "$root/$family" -cf - "$name" | pigz -1 > "$partial"
  mv "$partial" "$archive"
  echo "$name $(stat -c%s "$archive")"
done
done
