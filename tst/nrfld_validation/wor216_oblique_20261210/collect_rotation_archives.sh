#!/usr/bin/env bash
# Reuse an existing SSH ControlMaster; download and unpack only complete archives.
set -euo pipefail
socket=${1:?pass existing SSH ControlMaster socket}
local_root=${2:?pass local archive root}
remote=mizutaniks@xd02.cfca.nao.ac.jp
remote_root=/work/mizutaniks/wor216_rotation_20261210/archives
mkdir -p "$local_root"
for family in low_runs low_pilots; do
  if [[ "$family" == low_runs ]]; then
    archives="$local_root/xd_archives"
    extracted="$local_root/xd_archived_runs"
  else
    archives="$local_root/xd_pilot_archives"
    extracted="$local_root/xd_pilot_archived_runs"
  fi
  mkdir -p "$archives" "$extracted"
  rsync -a --exclude='*.partial.*' \
    -e "ssh -S $socket -o ControlMaster=no" \
    "$remote:$remote_root/$family/" "$archives/"
  for archive in "$archives/"*.tar.gz; do
    [[ -f "$archive" ]] || continue
    name=${archive##*/}; name=${name%.tar.gz}
    marker="$extracted/$name/.unpacked"
    [[ -f "$marker" ]] && continue
    gzip -t "$archive"
    tar -xzf "$archive" -C "$extracted"
    touch "$marker"
  done
done
