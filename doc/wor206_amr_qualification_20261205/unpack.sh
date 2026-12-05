#!/usr/bin/env bash
set -euo pipefail

package="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
destination="${1:?usage: unpack.sh DESTINATION}"
mkdir -p "$destination"
for source in "$package"/raw/*; do
  case_name="$(basename "$source")"
  mkdir -p "$destination/$case_name"
  cp "$package/inputs/$case_name.input" "$destination/$case_name/input.used"
  gzip -dc "$package/logs/$case_name.log.gz" > "$destination/$case_name/run.log"
  for compressed in "$source"/*.gz; do
    name="$(basename "$compressed" .gz)"
    gzip -dc "$compressed" > "$destination/$case_name/$name"
  done
done
