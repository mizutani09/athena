#!/bin/bash
# Stage only the pinned post-merge source and reproducible performance inputs.
set -euo pipefail
commit=54494e9ee31c8abf87e2a7b9429748516383dd5d
src_tree=62db17d416cd7f2e733b134d95f939a7c33746cf
remote=mizutaniks@xd02.cfca.nao.ac.jp
control=/tmp/athena-xd-%r@%h:%p
remote_root=/work/mizutaniks/fld_postmerge_perf_20261206
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
test "$(git -C "$repo" rev-parse "$commit:src")" = "$src_tree"
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 -o ControlPath="$control" -O check "$remote" >/dev/null 2>&1; then
  ssh -fN -o BatchMode=yes -o ConnectTimeout=10 -o ConnectionAttempts=1 \
    -o ControlMaster=yes -o ControlPersist=8h -o ControlPath="$control" "$remote"
fi
ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath="$control" "$remote" \
  "mkdir -p '$remote_root/source' '$remote_root/table_overlay'"
stage_dir=$(mktemp -d)
trap 'rm -rf "$stage_dir"' EXIT
git -C "$repo" archive --format=tar.gz --output="$stage_dir/source.tar.gz" "$commit"
sha256sum "$stage_dir/source.tar.gz" > "$stage_dir/source_archive.sha256"
scp -o BatchMode=yes -o ControlMaster=auto -o ControlPath="$control" \
  "$stage_dir/source.tar.gz" "$remote:$remote_root/source.tar.gz"
files=(athinput.weak64 src.sha256 build_pilot.sbatch run_weak.sbatch
       build_table_overlay_pilot.sbatch run_matched_table_overlay.sbatch
       run_matched_ideal.sbatch analyze_weak.py analyze_matched_ideal.py
       analyze_phase_spread.py)
for index in "${!files[@]}"; do files[$index]="$here/${files[$index]}"; done
scp -o BatchMode=yes -o ControlMaster=auto -o ControlPath="$control" \
  "${files[@]}" "$remote:$remote_root/"
scp -o BatchMode=yes -o ControlMaster=auto -o ControlPath="$control" \
  "$here/table_overlay/athinput.nrfld_performance_table_64" \
  "$here/table_overlay/nrfld_performance_table.cpp" \
  "$remote:$remote_root/table_overlay/"
ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath="$control" "$remote" \
  "cd '$remote_root' && tar -xzf source.tar.gz -C source && cd source && sha256sum -c ../src.sha256 > ../source_inventory_check.log && sha256sum ../src.sha256 ../source.tar.gz"
cat "$stage_dir/source_archive.sha256"
