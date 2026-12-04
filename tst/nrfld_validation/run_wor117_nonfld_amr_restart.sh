#!/usr/bin/env bash
# Compare an FLD-disabled MHD/CT adaptive AMR restart with a continuous run.
# Run from the publication worktree. All builds and outputs go to a new temp dir.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
out=${1:?new output directory required}
[[ ! -e $out ]] || { echo "Output already exists: $out" >&2; exit 2; }
mkdir -p "$out"
out=$(realpath "$out")
printf '%s\n' 'candidate=2719d60f079ef089e6800902f7d9a6a9b8112765' \
  'upstream=1395e2f543f4368d448cb1a2cf92ba1f910e3416' \
  'configure=--prob=linear_wave --coord=cartesian -b --flux=hlld -mpi --ccmd=mpicxx' \
  'ranks=2; cycles=10; restart_at=5; FLD=disabled' > "$out/manifest.txt"
for role in candidate upstream; do
  if [[ $role == candidate ]]; then
    ref=2719d60f079ef089e6800902f7d9a6a9b8112765
  else
    ref=1395e2f543f4368d448cb1a2cf92ba1f910e3416
  fi
  dest="$out/$role"
  mkdir -p "$dest/source" "$dest/continuous" "$dest/split"
  git -C "$repo" archive "$ref" configure.py Makefile.in src inputs/mhd/athinput.linear_wave2d_amr | tar -xf - -C "$dest/source"
  (
    cd "$dest/source"
    python3 configure.py --prob=linear_wave --coord=cartesian -b --flux=hlld -mpi --ccmd=mpicxx > "$dest/configure.log" 2>&1
    make -j4 > "$dest/build.log" 2>&1
  )
  sha256sum "$dest/source/bin/athena" > "$dest/binary.sha256"
  cp "$dest/source/inputs/mhd/athinput.linear_wave2d_amr" "$dest/input.used"
  sed -i '/^<output1>/a dcycle = 1' "$dest/input.used"
  sed -i '/^<output2>/a dcycle = 5' "$dest/input.used"
  cat >> "$dest/input.used" <<'EOF'

<output3>
file_type = rst
dt = -1
dcycle = 5
EOF
  sha256sum "$dest/input.used" > "$dest/input.sha256"
  bin="$dest/source/bin/athena"
  common=(time/cfl_number=0.3 time/ncycle_out=10 output1/dt=-1 output1/dcycle=1 output2/file_type=vtk output2/dt=-1 output2/dcycle=5 output3/dt=-1 output3/dcycle=5)
  mpirun -np 2 "$bin" -i "$dest/input.used" -d "$dest/continuous" "${common[@]}" time/nlim=10 > "$dest/continuous.log" 2>&1
  rg -q 'Terminating on cycle limit' "$dest/continuous.log" || { cat "$dest/continuous.log" >&2; exit 3; }
  mpirun -np 2 "$bin" -i "$dest/input.used" -d "$dest/split" "${common[@]}" time/nlim=5 > "$dest/split_first.log" 2>&1
  rg -q 'Terminating on cycle limit' "$dest/split_first.log" || { cat "$dest/split_first.log" >&2; exit 3; }
  rst=$(find "$dest/split" -maxdepth 1 -name '*.rst' -type f | sort | tail -1)
  [[ -n $rst ]] || { echo "No restart for $role" >&2; exit 3; }
  sha256sum "$rst" > "$dest/restart.sha256"
  mpirun -np 2 "$bin" -r "$rst" -d "$dest/split" "${common[@]}" time/nlim=10 > "$dest/split_second.log" 2>&1
  for log in "$dest"/continuous.log "$dest"/split_first.log "$dest"/split_second.log; do
    rg -q 'Terminating on cycle limit' "$log"
  done
  find "$dest/continuous" "$dest/split" -maxdepth 1 -type f -printf '%P %s bytes\n' | sort > "$dest/files.txt"
  sha256sum "$dest"/continuous/*.hst "$dest"/split/*.hst > "$dest/histories.sha256"
done
python3 "$repo/tst/nrfld_validation/compare_wor117_nonfld_amr_restart.py" "$out"
