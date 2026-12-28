#!/usr/bin/env bash
# WOR-239: repeated full-run A/B/C cost on XD2000, including B's guard/fallback.
#SBATCH --job-name=wor239_cost
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --exclusive
#SBATCH --output=/work/mizutaniks/wor239_perf_20261229/slurm_%j.out

set -euo pipefail
root=/work/mizutaniks/wor239_perf_20261229
source_dir="$root/source"
run_root="$root/run_${SLURM_JOB_ID}"
mkdir -p "$run_root"
cd "$source_dir"
export OMP_NUM_THREADS=1
# The login conda environment can otherwise preload its own libmpi.so.12
# ahead of the Intel MPI used by mpiicpx and the site HDF5 library.
export LD_LIBRARY_PATH="/work/opt/intel/oneapi/mpi/2021.15/lib:${LD_LIBRARY_PATH:-}"
printf 'job=%s node=%s source=%s\n' "$SLURM_JOB_ID" "$HOSTNAME" "$(git rev-parse HEAD)"
sha256sum "$root/source.patch.gz"
which mpiicpx

configure_build() {
  local problem=$1
  python3 configure.py --prob="$problem" --eos=adiabatic -nrmgfld \
    -hdf5 -h5double -mpi --flux=hllc --cxx=icpx --mpiccmd=mpiicpx \
    > "$run_root/config_${problem}.log"
  make -j8 > "$run_root/build_${problem}.log" 2>&1
  cp bin/athena "$run_root/athena_${problem}"
  sha256sum "$run_root/athena_${problem}" > "$run_root/binary_${problem}.sha256"
  ldd "$run_root/athena_${problem}" > "$run_root/libraries_${problem}.txt"
  grep -q 'libmpi.so.12 => /work/opt/intel/oneapi/mpi/2021.15/lib/' \
    "$run_root/libraries_${problem}.txt"
}

make_sound_input() {
  awk '/^<fld>/{print; print "radiation_star_state = A";
    print "radiation_star_diagnostics = true";
    print "include_mixed_frame_terms = true";
    print "mixed_frame_transport = true"; next}
    /^<problem>/{print; print "wor239_acoustic = false";
    print "wor239_nonlinear_simple_wave = true";
    print "wor239_erad0 = 2.0"; next} {print}' \
    inputs/radiation/athinput.nrfld_sound > "$run_root/sound.input"
}

make_expansion_input() {
  awk '/^<fld>/{print; print "radiation_star_state = A";
    print "radiation_star_diagnostics = true";
    print "include_mixed_frame_terms = true";
    print "mixed_frame_transport = true"; next} {print}' \
    inputs/radiation/athinput.nrfld_shock_tube > "$run_root/expansion.input"
}

printf 'case,repeat,mode,cycles,cpu_seconds,cpu_seconds_per_cycle,star_attempts,star_fallbacks,newton_retries\n' \
  > "$run_root/timings.csv"

record_run() {
  python3 - "$1" "$2" "$3" "$4" >> "$run_root/timings.csv" <<'PY'
import re
import sys
case, repeat, mode, filename = sys.argv[1:]
log = open(filename).read()
assert 'Terminating on time limit' in log and 'FATAL ERROR' not in log
assert f'[WOR239_STAR_CONFIG] mode={mode} ' in log
cpu = float(re.search(r'cpu time used\s*=\s*([\deE+.-]+)', log)[1])
cycles = int(re.search(r'time=[\deE+.-]+ cycle=(\d+)', log)[1])
counts = [tuple(map(int, x)) for x in re.findall(
    r'attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)',
    log)]
attempts = sum(x[0] for x in counts)
fallbacks = sum(sum(x[1:]) for x in counts)
retries = log.count('[NR_BACKWARD_RETRY]')
print(f'{case},{repeat},{mode},{cycles},{cpu:.17g},{cpu/cycles:.17g},'
      f'{attempts},{fallbacks},{retries}')
PY
}

run_case() {
  local case_name=$1
  local binary=$2
  local input=$3
  for repeat in 0 1 2 3 4 5 6; do
    local order
    case $((repeat % 3)) in
      0) order='A B C' ;;
      1) order='B C A' ;;
      2) order='C A B' ;;
    esac
    for mode in $order; do
      local dir="$run_root/${case_name}_r${repeat}_${mode}"
      mkdir -p "$dir"
      local log="$dir/run.log"
      if [[ $case_name == sound ]]; then
        srun --ntasks=2 --cpus-per-task=4 --cpu-bind=cores "$binary" \
          -i "$input" -d "$dir" "job/problem_id=wor239_${case_name}_${mode}" \
          mesh/nx1=128 mesh/nx2=4 mesh/nx3=4 \
          mesh/x2min=0 mesh/x2max=0.03125 mesh/x3min=0 mesh/x3max=0.03125 \
          meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
          output2/x2_slice=0.015625 output2/x3_slice=0.015625 \
          output3/x2_slice=0.015625 output3/x3_slice=0.015625 \
          output2/dcycle=10000 output3/dcycle=10000 \
          time/cfl_number=0.08 time/tlim=0.1 time/nlim=10000 \
          problem/amp=0.5 problem/kappa_P=1e-20 problem/kappa_R=1e20 \
          fld/include_radiation_force=true \
          "fld/radiation_star_state=$mode" > "$log" 2>&1
      else
        srun --ntasks=2 --cpus-per-task=4 --cpu-bind=cores "$binary" \
          -i "$input" -d "$dir" "job/problem_id=wor239_${case_name}_${mode}" \
          mesh/nx1=32 mesh/nx2=4 mesh/nx3=4 \
          mesh/x2min=0 mesh/x2max=0.125 mesh/x3min=0 mesh/x3max=0.125 \
          meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
          output2/x2_slice=0.0625 output2/x3_slice=0.0625 \
          output3/x2_slice=0.0625 output3/x3_slice=0.0625 \
          output2/dt=0.0001 output3/dt=0.0001 \
          time/cfl_number=0.01 time/tlim=0.0001 time/nlim=300 \
          problem/v0_L=-1e8 problem/v0_R=1e8 \
          fld/include_radiation_force=true \
          "fld/radiation_star_state=$mode" > "$log" 2>&1
      fi
      record_run "$case_name" "$repeat" "$mode" "$log"
      tail -1 "$run_root/timings.csv"
    done
  done
}

configure_build nrfld_sound
make_sound_input
run_case sound "$run_root/athena_nrfld_sound" "$run_root/sound.input"
configure_build nrfld_shock_tube
make_expansion_input
run_case expansion "$run_root/athena_nrfld_shock_tube" "$run_root/expansion.input"
printf 'completed job=%s output=%s\n' "$SLURM_JOB_ID" "$run_root"
