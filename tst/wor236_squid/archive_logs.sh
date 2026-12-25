#!/bin/bash
# Archive all text, rank timers, resource receipts and histories; large HDF5
# fields remain on SQUID and are checked separately by compare_fields.py.
set -euo pipefail
root=${1:?remote result root required}
destination=${2:?archive destination required}
families=(pilots screens dt_screens dt_low dt_crossover newtoncap_screens main_abcg paired_rss)
present=()
for family in "${families[@]}"; do
  [[ -d $root/$family ]] && present+=("$family")
done
mkdir -p "$(dirname "$destination")"
tar -C "$root" --exclude='*.athdf' --exclude='*.rst' --exclude='core.*' \
  -czf "$destination" "${present[@]}"
sha256sum "$destination"
