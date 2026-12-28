#!/usr/bin/env bash
# Phase timing of variable-lambda radiative shock, alternating B/C order.
#SBATCH --job-name=wor239_shockcost
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor239_perf_20261229/shockcost_%j.out
set -euo pipefail
root=/work/mizutaniks/wor239_perf_20261229
binary="$root/ref_376164/athena"
run_root="$root/shockcost_${SLURM_JOB_ID}"
mkdir -p "$run_root"
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="/work/opt/intel/oneapi/mpi/2021.15/lib:${LD_LIBRARY_PATH:-}"
sha256sum "$binary" > "$run_root/binary.sha256"
printf 'job=%s source=%s binary=%s\n' \
  "$SLURM_JOB_ID" "$(git -C "$root/source" rev-parse HEAD)" "$binary"
cat "$root/ref_376164/input" > "$run_root/input"
printf '\n<performance>\nenabled = true\nwarmup = 5\nwor239_flux_breakdown = true\n' \
  >> "$run_root/input"
repeats=${WOR239_REPEATS:-6}
for ((r=0; r<repeats; r++)); do
  if ((r % 2 == 0)); then order='B C'; else order='C B'; fi
  for mode in $order; do
    dir="$run_root/r${r}_${mode}"
    mkdir -p "$dir"
    srun --ntasks=2 --cpus-per-task=4 --cpu-bind=cores "$binary" \
      -i "$run_root/input" -d "$dir" "job/problem_id=wor239_cost_${mode}" \
      mesh/nx1=256 mesh/nx2=16 mesh/nx3=8 \
      mesh/x2min=0 mesh/x2max=0.0625 \
      mesh/x3min=0 mesh/x3max=0.03125 \
      meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
      output2/x2_slice=0.03125 output2/x3_slice=0.015625 \
      output3/x2_slice=0.03125 output3/x3_slice=0.015625 \
      output1/dcycle=10000 output2/dt=100 output3/dt=100 \
      time/ncycle_out=10000 time/nlim=500 time/tlim=0.002 \
      time/cfl_number=0.005 \
      problem/v0_L=0 problem/v0_R=0 \
      problem/rho0_L=1e-5 problem/rho0_R=1e-5 \
      problem/T0_L=1.5e6 problem/T0_R=3e5 \
      fld/const_opacity_P=1e-20 fld/const_opacity_R=0.01 \
      fld/include_radiation_force=true "fld/radiation_star_state=$mode" \
      > "$dir/run.log" 2>&1
    grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$dir/run.log"
    grep -q 'Terminating on time limit' "$dir/run.log"
    test -s "$dir/performance_rank0.json"
    test -s "$dir/performance_rank1.json"
    test -s "$dir/wor239_cost_rank0.json"
    test -s "$dir/wor239_cost_rank1.json"
    printf 'completed repeat=%s mode=%s\n' "$r" "$mode"
  done
done
