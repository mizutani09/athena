#!/usr/bin/env bash
# High-resolution continuation of the density-ratio-1000 test.
#SBATCH --job-name=wor239_rho2048
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor239_perf_20261229/contrast_high_%j.out
set -euo pipefail
root=/work/mizutaniks/wor239_perf_20261229
binary="$root/ref_376164/athena"
run_root="$root/contrast_high_2048"
mode=${WOR239_CONTRAST_MODE:?Set B or C}
[[ $mode == B || $mode == C ]]
mkdir -p "$run_root"
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="/work/opt/intel/oneapi/mpi/2021.15/lib:${LD_LIBRARY_PATH:-}"
sha256sum "$binary" > "$run_root/binary_${mode}.sha256"
printf 'job=%s mode=%s source=%s binary=%s\n' \
  "$SLURM_JOB_ID" "$mode" "$(git -C "$root/source" rev-parse HEAD)" \
  "$binary" | tee "$run_root/job_${mode}.txt"
n=2048
width=$(awk -v n="$n" 'BEGIN{printf "%.17g",4/n}')
slice=$(awk -v n="$n" 'BEGIN{printf "%.17g",2/n}')
dir="$run_root/n${n}_${mode}"
mkdir -p "$dir"
srun --ntasks=2 --cpus-per-task=4 --cpu-bind=cores "$binary" \
  -i "$root/contrast_376173/input" -d "$dir" \
  "job/problem_id=wor239_ref_${mode}" \
  "mesh/nx1=$n" mesh/nx2=4 mesh/nx3=4 \
  mesh/x2min=0 "mesh/x2max=$width" mesh/x3min=0 "mesh/x3max=$width" \
  meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
  "output2/x2_slice=$slice" "output2/x3_slice=$slice" \
  "output3/x2_slice=$slice" "output3/x3_slice=$slice" \
  output1/dcycle=10000 output2/dt=0.0001 output3/dt=0.0001 \
  time/ncycle_out=10000 time/nlim=2000 time/tlim=0.0001 \
  time/cfl_number=0.003 \
  problem/v0_L=0 problem/v0_R=0 \
  problem/rho0_L=1e-5 problem/rho0_R=1e-8 \
  problem/T0_L=1.5e6 problem/T0_R=3e5 \
  fld/const_opacity_P=1e-20 fld/const_opacity_R=0.01 \
  fld/include_radiation_force=true "fld/radiation_star_state=$mode" \
  > "$dir/run.log" 2>&1
grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$dir/run.log"
grep -q 'Terminating on time limit' "$dir/run.log"
test -s "$dir/wor239_ref_${mode}.prim_x_slice.00001.athdf"
printf 'completed n=%s mode=%s\n' "$n" "$mode"
