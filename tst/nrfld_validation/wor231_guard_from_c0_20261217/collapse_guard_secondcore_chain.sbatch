#!/bin/bash -l
#SBATCH --partition=M-large-a,P-large-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=24:00:00
#SBATCH --job-name=w231_guard_2core
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/guard_from_c0_20261217/main/slurm-%j.out

set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
chain="$root/guard_from_c0_20261217/main"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
binary="$root/guard_from_c0_20261217/athena_guard_frozen"
input="$root/guard_from_c0_20261217/input_guard_c0.in"
output="$chain/output"
mkdir -p "$output" "$chain/logs" "$chain/provenance"
if [[ ! -s "$chain/state.txt" ]]; then
  first="$root/guard_from_c0_20261217/first_100"
  [[ -s "$first/status.txt" && -s "$first/output/collapse_guard.final.rst" && -s "$first/output/collapse_guard.hst" ]] || { echo 'FAIL missing verified c130'; exit 1; }
  [[ $(python3 "$reader" "$first/output/collapse_guard.final.rst" --field cycle) == 130 ]] || { echo 'FAIL c130 cycle'; exit 1; }
  cp --reflink=auto "$first/output/collapse_guard.final.rst" "$output/collapse_guard.final.rst"
  cp "$first/output/collapse_guard.hst" "$output/collapse_guard.hst"
  echo '130 11 2' > "$chain/state.txt"
fi
if [[ -s "$chain/failure.txt" || -s "$chain/SECOND_CORE_CANDIDATE" ]]; then
  echo "SKIP previous terminal state"; exit 0
fi
if [[ ! -s "$binary" || ! -s "$input" ]]; then
  echo "FAIL missing binary or input" | tee "$chain/failure.txt"; exit 1
fi
[[ $(sha256sum "$binary" | cut -d' ' -f1) == debfd188cf95e8bb067e245daec5c3b425a26827adb9c488ce38347fb206ab97 ]] || { echo "FAIL binary SHA" | tee "$chain/failure.txt"; exit 1; }
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
# If the full coarse-fine tangential trial stalls, retry the same step with
# two-point face reconstruction. Verified from the production c1430 restart.
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
unset ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION
cd "$root"
{
  date -Is
  echo "source_base=f173246c045a6bab40d7fb602157be3df23f40e0 guard_composite_binary_sha256=debfd188cf95e8bb067e245daec5c3b425a26827adb9c488ce38347fb206ab97"
  echo "job=$SLURM_JOB_ID ranks=$SLURM_NTASKS nodes=$SLURM_JOB_NUM_NODES"
  echo "gravity=FMG_auto_threshold0_mporder2"
  echo "physics=rotating_weak_field_table_EOS_extended_opacity"
  sha256sum "$binary" "$input" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
  module list 2>&1
} > "$chain/provenance/job_${SLURM_JOB_ID}.txt"
if [[ ! -s "$chain/progress.csv" ]]; then
  echo 'job,segment,start_cycle,end_cycle,level,blocks,time,rho_max,Tgas_max,jeans_min,gas_mass,divB_max,Lz,elapsed_sec,exit_code,reason' > "$chain/progress.csv"
fi
if [[ ! -s "$chain/state.txt" ]]; then
  echo '0 2 0' > "$chain/state.txt"
fi
read -r current level segment < "$chain/state.txt"
started=$(date +%s)
label=collapse_guard
rst="$output/$label.final.rst"
hst="$output/$label.hst"
if (( current > 0 )); then
  blocks_at_start=$(python3 "$reader" "$rst" --field meshblocks)
else
  blocks_at_start=64
fi
if (( blocks_at_start < SLURM_NTASKS )); then
  echo "STOP_RANK_GATE job=$SLURM_JOB_ID cycle=$current blocks=$blocks_at_start ranks=$SLURM_NTASKS" | tee -a "$chain/status.log"
  exit 1
fi
while true; do
  remaining=$(( 24*3600 - ($(date +%s) - started) ))
  if (( remaining < 1200 )); then
    echo "STOP_WALL_BUDGET job=$SLURM_JOB_ID cycle=$current" | tee -a "$chain/status.log"
    exit 0
  fi
  if (( current > 0 )); then
    [[ -s "$rst" ]] || { echo "FAIL missing restart" | tee "$chain/failure.txt"; exit 1; }
    actual=$(python3 "$reader" "$rst" --field cycle)
    [[ "$actual" == "$current" ]] || { echo "FAIL restart cycle=$actual state=$current" | tee "$chain/failure.txt"; exit 1; }
  fi
  rho=0; temp=14; jeans=99
  if [[ -s "$hst" ]]; then
    read -r rho temp jeans < <(awk '!/^#/ && NF>35 {a=$16;b=$20;c=$35} END{print a,b,c}' "$hst")
  fi
  # Add one AMR level before the 16-cell Jeans floor. Keep the previously
  # accepted checkpoint if a segment unexpectedly crosses that floor.
  if python3 - "$jeans" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[1]) < 26 else 1)
PY
  then
    if (( level < 22 )); then
      level=$((level+1))
      echo "REFINE cycle=$current level=$level jeans=$jeans" | tee -a "$chain/status.log"
    fi
  fi
  read -r steps hdf_interval < <(python3 - "$rho" "$temp" <<'PY'
import sys
r, t = map(float, sys.argv[1:])
if r < 1e-10: print(100, 100)
elif r < 1e-8: print(500, 200)
elif r < 1e-6: print(200, 100)
elif r < 1e-4: print(50, 50)
elif r < 1e-2: print(20, 20)
else: print(5, 5)
PY
  )
  target=$((current + steps))
  runtime=$((remaining - 600))
  if (( runtime > 3600 )); then runtime=3600; fi
  printf -v wallarg '%02d:%02d:%02d' $((runtime/3600)) $(((runtime%3600)/60)) $((runtime%60))
  log="$chain/logs/segment_$(printf '%06d' "$segment")_job_${SLURM_JOB_ID}.log"
  echo "START job=$SLURM_JOB_ID segment=$segment cycle=$current target=$target level=$level rho=$rho T=$temp jeans=$jeans" | tee -a "$chain/status.log"
  if (( current == 0 )); then
    source_arg=(-i "$input")
  else
    source_arg=(-r "$rst")
    cp --reflink=auto "$rst" "$chain/previous_segment_start.rst.tmp"
    mv -f "$chain/previous_segment_start.rst.tmp" "$chain/previous_segment_start.rst"
    printf 'cycle=%s level=%s job=%s segment=%s\n' "$current" "$level" "$SLURM_JOB_ID" "$segment" > "$chain/previous_segment_start.meta"
  fi
  before=$(date +%s)
  set +e
  mpirun -np "$SLURM_NTASKS" "$binary" "${source_arg[@]}" -d "$output" -t "$wallarg" \
    job/problem_id="$label" mesh/numlevel="$level" \
    time/cfl_number=0.3 time/tlim=10000 time/nlim="$target" time/ncycle_out=100 \
    output1/dcycle=1 output2/dcycle="$hdf_interval" output4/dcycle=1000000 \
    nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
    nrfld/jacobian_check_each_cycle=false > "$log" 2>&1
  code=$?
  set -e
  elapsed=$(( $(date +%s) - before ))
  if (( code != 0 )); then
    # A positively identified MPI startup failure may be retried once in the
    # next allocation; an application failure must stop the dependency chain.
    if grep -Eiq 'Fatal error in (PMPI_|MPI_Init|internal_Init)|fi_getinfo\(\).*failed|libfabric.*(failed|error)|PMI.*(failed|error)|HYDRA.*(failed|error)' "$log" \
      && ! grep -Eq 'FATAL ERROR|Newton-Raphson solve failed' "$log"; then
      retries=0
      [[ -s "$chain/mpi_retry_count.txt" ]] && retries=$(<"$chain/mpi_retry_count.txt")
      retries=$((retries+1)); echo "$retries" > "$chain/mpi_retry_count.txt"
      if (( retries <= 2 )); then
        echo "RETRY_MPI_START job=$SLURM_JOB_ID cycle=$current count=$retries" | tee -a "$chain/status.log"
        exit 0
      fi
    fi
    echo "FAIL_RUN job=$SLURM_JOB_ID cycle=$current code=$code log=$log" | tee "$chain/failure.txt"
    exit 1
  fi
  [[ -s "$rst" && -s "$hst" ]] || { echo "FAIL missing output job=$SLURM_JOB_ID segment=$segment" | tee "$chain/failure.txt"; exit 1; }
  after=$(python3 "$reader" "$rst" --field cycle)
  [[ "$after" =~ ^[0-9]+$ && "$after" -gt "$current" ]] || { echo "FAIL no cycle progress" | tee "$chain/failure.txt"; exit 1; }
  blocks=$(python3 "$reader" "$rst" --field meshblocks)
  read -r simtime rho temp jeans mass divb lz < <(awk '!/^#/ && NF>35 {a=$1;b=$16;c=$20;d=$35;e=$23;f=$24;g=$25} END{print a,b,c,d,e,f,g}' "$hst")
  reason=CONTINUE
  if ! grep -q '^\[SCHUR_DRIVER\].*post_schur_smooth=0' "$log"; then reason=FAIL_POST_SMOOTH; fi
  if grep -q '^\[NR_TANGENTIAL_FULL_RETRY\]' "$log"; then reason=FAIL_FALLBACK; fi
  nr_count=$(grep -c '^\[NR\] status=converged' "$log" || true)
  if (( nr_count < after-current )); then reason=FAIL_NR_STATUS; fi
  opacity_line=$(grep '^FLD_OPACITY_DIAGNOSTICS ' "$log" | tail -1 || true)
  if [[ "$opacity_line" =~ ^FLD_OPACITY_DIAGNOSTICS[[:space:]]out_of_domain=([0-9]+)[[:space:]]clamped=([0-9]+)[[:space:]]negative_results=0[[:space:]]zero_results=0[[:space:]]nonfinite_results=0$ ]]; then
    opacity_out=${BASH_REMATCH[1]}
    opacity_clamped=${BASH_REMATCH[2]}
    if (( opacity_out != opacity_clamped )); then reason=FAIL_OPACITY_DIAGNOSTICS; fi
    if (( opacity_out > 0 )); then
      echo "OPACITY_TRANSIENT_CLAMP job=$SLURM_JOB_ID segment=$segment cycle=$current..$after count=$opacity_out" | tee -a "$chain/status.log"
    fi
  else
    reason=FAIL_OPACITY_DIAGNOSTICS
  fi
  if ! grep -q '^\[WOR92_OPACITY_ACCEPTED\] cycle=' "$log"; then
    reason=FAIL_ACCEPTED_OPACITY_GUARD
  fi
  if ! python3 - "$rho" "$temp" "$jeans" "$mass" <<'PY'
import math,sys
r,t,j,m=map(float,sys.argv[1:])
raise SystemExit(0 if all(map(math.isfinite,(r,t,j,m))) and r>0 and t>0 and j>=16 and m>0 and t<60000 else 1)
PY
  then reason=FAIL_PHYSICAL_GUARD; fi
  if [[ "$reason" == CONTINUE ]] && python3 - "$rho" "$temp" <<'PY'
import sys
r,t=map(float,sys.argv[1:]); raise SystemExit(0 if r>=0.04 and t>=40000 else 1)
PY
  then reason=SECOND_CORE_CANDIDATE; fi
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$SLURM_JOB_ID" "$segment" "$current" "$after" "$level" "$blocks" "$simtime" "$rho" "$temp" "$jeans" "$mass" "$divb" "$lz" "$elapsed" "$code" "$reason" >> "$chain/progress.csv"
  echo "END job=$SLURM_JOB_ID cycle=$after level=$level blocks=$blocks rho=$rho T=$temp jeans=$jeans reason=$reason" | tee -a "$chain/status.log"
  if [[ "$reason" == FAIL_* ]]; then
    echo "$reason job=$SLURM_JOB_ID cycle=$after log=$log" | tee "$chain/failure.txt"
    exit 1
  fi
  current=$after; segment=$((segment+1))
  printf '%s %s %s\n' "$current" "$level" "$segment" > "$chain/state.txt.tmp"
  mv -f "$chain/state.txt.tmp" "$chain/state.txt"
  echo 0 > "$chain/mpi_retry_count.txt"
  if [[ "$reason" == SECOND_CORE_CANDIDATE ]]; then
    printf 'job=%s cycle=%s rho=%s T=%s restart=%s\n' "$SLURM_JOB_ID" "$current" "$rho" "$temp" "$rst" | tee "$chain/SECOND_CORE_CANDIDATE"
    exit 0
  fi
  scale_gate=${COLLAPSE_SCALE_GATE_BLOCKS:-0}
  if (( scale_gate > 0 && blocks >= scale_gate )); then
    echo "SCALE_READY job=$SLURM_JOB_ID cycle=$current blocks=$blocks ranks_next=$scale_gate" | tee -a "$chain/status.log"
    exit 0
  fi
done
