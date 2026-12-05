#!/usr/bin/env bash
set -euo pipefail

package="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
destination="${1:?usage: unpack.sh DESTINATION}"
mkdir -p "$destination"
for source in "$package"/raw/*; do
  name="$(basename "$source")"
  case "$name" in
    regrid_restart_seed) target="$destination/regrid_default/restart_seed" ;;
    regrid_restart_refine) target="$destination/regrid_default/restart_refine" ;;
    *) target="$destination/$name" ;;
  esac
  mkdir -p "$target"
  if [[ -f "$source/input.used" ]]; then cp "$source/input.used" "$target/"; fi
  if [[ -f "$source/binary.sha256" ]]; then cp "$source/binary.sha256" "$target/"; fi
  if [[ -f "$source/summary.json" ]]; then cp "$source/summary.json" "$target/"; fi
  if [[ -f "$source/n32_shared.tar.gz" ]]; then
    tar -xzf "$source/n32_shared.tar.gz" -C "$target"
  fi
  for compressed in "$source"/*.gz; do
    [[ -f "$compressed" ]] || continue
    [[ "$compressed" == */n32_shared.tar.gz ]] && continue
    relative="${compressed#"$source"/}"
    mkdir -p "$target/$(dirname "$relative")"
    gzip -dc "$compressed" > "$target/${relative%.gz}"
  done
done
