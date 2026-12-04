#!/usr/bin/env bash
# Run identical short FLD-disabled HD/MHD/gravity gates on two source snapshots.
# Usage: run_wor117_nonfld_smoke.sh SNAPSHOT_DIRECTORY OUTPUT_DIRECTORY
# The caller supplies a disposable snapshot; configure/make change that tree.
set -euo pipefail
source_dir=${1:?source snapshot}
output_dir=${2:?output directory}
mkdir -p "$output_dir"
cd "$source_dir"

run_case() {
  local name=$1 input=$2
  shift 2
  mkdir -p "$output_dir/$name"
  printf '%q ' "$@" > "$output_dir/$name/configure.args"
  if [[ ${WOR117_REUSE_CASE:-} == "$name" ]]; then
    sha256sum -c "$output_dir/$name/binary.sha256" > "$output_dir/$name/reuse.log"
  else
    python3 configure.py "$@" > "$output_dir/$name/configure.log" 2>&1
    make clean > "$output_dir/$name/clean.log" 2>&1
    make -j4 > "$output_dir/$name/build.log" 2>&1
  fi
  sha256sum bin/athena > "$output_dir/$name/binary.sha256"
  local run=$output_dir/$name/run
  if [[ -e $run ]]; then
    echo "Refusing to reuse nonempty run directory: $run" >&2
    exit 2
  fi
  mkdir -p "$run"
  local input_used=$output_dir/$name/input.used
  cp "$input" "$input_used"
  sed -i '/^<output1>/a dcycle = 1' "$input_used"
  sed -i '/^<output2>/a dcycle = 1' "$input_used"
  if [[ $name == hydro ]]; then
    printf '\n<meshblock>\nnx1 = 128\nnx2 = 1\nnx3 = 1\n' >> "$input_used"
  fi
  sha256sum "$input_used" > "$output_dir/$name/input.sha256"
  case $name in
    hydro)
      mpirun -np 2 bin/athena -i "$input_used" -d "$run" \
        time/nlim=5 output1/dt=-1 output2/dt=-1 \
        output2/dcycle=5 > "$output_dir/$name/stdout.log" 2>&1 ;;
    mhd)
      mpirun -np 2 bin/athena -i "$input_used" -d "$run" \
        mesh/nx1=64 mesh/nx2=64 meshblock/nx1=32 meshblock/nx2=32 \
        time/nlim=5 output1/dt=-1 output1/dcycle=5 output2/dt=-1 \
        output2/dcycle=5 > "$output_dir/$name/stdout.log" 2>&1 ;;
    gravity)
      mpirun -np 2 bin/athena -i "$input_used" -d "$run" \
        mesh/nx1=16 mesh/nx2=8 mesh/nx3=8 \
        meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
        time/nlim=2 output1/dt=-1 output1/dcycle=2 output2/dt=-1 \
        output2/dcycle=2 > "$output_dir/$name/stdout.log" 2>&1 ;;
  esac
  grep -q 'Terminating on cycle limit' "$output_dir/$name/stdout.log"
  sha256sum "$run"/*.hst > "$output_dir/$name/history.sha256"
}

for case_name in ${WOR117_CASES:-hydro mhd gravity}; do
  case $case_name in
    hydro) run_case hydro inputs/hydro/athinput.sod \
      --prob=shock_tube --coord=cartesian -mpi -hdf5 --ccmd=mpicxx ;;
    mhd) run_case mhd inputs/mhd/athinput.orszag-tang \
      --prob=orszag_tang --coord=cartesian -b --flux=hlld -mpi --ccmd=mpicxx ;;
    gravity) run_case gravity inputs/hydro/athinput.jeans_3d \
      --prob=jeans --coord=cartesian --grav=mg -mpi --ccmd=mpicxx ;;
    *) echo "Unknown WOR117 case: $case_name" >&2; exit 2 ;;
  esac
done
