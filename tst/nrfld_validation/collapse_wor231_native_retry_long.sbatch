#!/bin/bash -l
#SBATCH --partition=M-large-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=23:50:00
#SBATCH --job-name=w231_retry_long
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/wor231_native_retry_long_20261217/slurm-%j.out
set -euo pipefail

root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
run="$root/opacity_gate/wor231_native_retry_long_20261217"
binary="$run/athena_retry"
source_mesh="$root/opacity_gate/wor231_native_retry_source_20261216/src/mesh/mesh_refinement.cpp"
source_newton="$root/opacity_gate/wor231_native_retry_source_20261216/src/newton_raphson/Newton_Raphson_driver.cpp"
initial="$root/opacity_gate/wor231_conservative_long_20261215/segments/w231_0017/output/w231_0017.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
expected_binary=3e94afd0cf7024ec284e08a8869c942f6e3467842a464a4ba8b09930d7195d76
expected_source=d106031500023ec291cf22bb8c3bfbd798df2eb7f5363f6866bb16ed5050f510
expected_newton=cf271b9553a02c951b75bb436dc48118855a10439efe5e07e69e9315b7626671
expected_restart=cc3b8c68cf36392f93fe3dc46aac7c88f4bde1ac3190be442e22f9dab5e15ad3
mkdir -p "$run/segments"
[[ $(sha256sum "$binary" | cut -d' ' -f1) == "$expected_binary" ]]
[[ $(sha256sum "$source_mesh" | cut -d' ' -f1) == "$expected_source" ]]
[[ $(sha256sum "$source_newton" | cut -d' ' -f1) == "$expected_newton" ]]
[[ $(sha256sum "$initial" | cut -d' ' -f1) == "$expected_restart" ]]
[[ $(python3 "$reader" "$initial" --field cycle) == 19885 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_AMR_MHD_CONSERVE=1
export ATHENA_AMR_MHD_MIN_T=13.0
export ATHENA_AMR_MHD_REMAP_TRACE=1
unset ATHENA_AMR_MHD_THERMAL_REMAP ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION
{
  date -Is
  echo 'candidate_branch=codex/wor231-conservative-retry-20261216'
  echo 'first_part_job=364970'
  echo 'base_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  sha256sum "$binary" "$source_mesh" "$source_newton" "$initial" "$root/athinput.collapse_c0" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" "$0"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
  module list 2>&1
} > "$run/provenance_job_${SLURM_JOB_ID}.txt"
if [[ ! -e "$run/state.txt" ]]; then
  printf '19885 14 0 %s\n' "$initial" > "$run/state.txt"
fi
if [[ ! -e "$run/progress.csv" ]]; then
  echo 'job,segment,start_cycle,end_cycle,level,blocks,time,rho_max,Tgas_max,jeans_min,gas_mass,divB_max,Lz,accepted_Tmin,remap_injected_groups,remap_injection_density_sum,elapsed_sec,reason' > "$run/progress.csv"
fi
read -r current level segment checkpoint < "$run/state.txt"
[[ -s "$checkpoint" && $(python3 "$reader" "$checkpoint" --field cycle) == "$current" ]]
[[ $(python3 "$reader" "$checkpoint" --field meshblocks) -ge "$SLURM_NTASKS" ]]
started=$(date +%s)
rho=1.552969449858015e-8; temp=1675; jeans=22.4034
if (( segment > 0 )); then
  read -r rho temp jeans < <(awk -F, 'END {print $8,$9,$10}' "$run/progress.csv")
fi
while true; do
  remaining=$(( 23*3600+50*60 - ($(date +%s)-started) ))
  if (( remaining < 1800 )); then
    echo "WALL_STOP cycle=$current checkpoint=$checkpoint" | tee "$run/status.txt"
    exit 0
  fi
  if python3 - "$jeans" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[1]) < 26 else 1)
PY
  then
    if (( level < 22 )); then level=$((level+1)); fi
  fi
  read -r steps hdf_interval < <(python3 - "$rho" <<'PY'
import sys
r=float(sys.argv[1])
if r<1e-8: print(500,200)
elif r<1e-6: print(200,100)
elif r<1e-4: print(50,50)
elif r<1e-2: print(20,20)
else: print(5,5)
PY
  )
  target=$((current+steps))
  name=$(printf 'w231r_%04d' "$segment")
  segdir="$run/segments/$name"
  mkdir -p "$segdir/output"
  [[ ! -e "$segdir/STARTED" ]]
  printf 'job=%s start=%s target=%s level=%s restart=%s\n' \
    "$SLURM_JOB_ID" "$current" "$target" "$level" "$checkpoint" > "$segdir/STARTED"
  runtime=$((remaining-600))
  if (( runtime > 7200 )); then runtime=7200; fi
  printf -v wallarg '%02d:%02d:%02d' $((runtime/3600)) $(((runtime%3600)/60)) $((runtime%60))
  before=$(date +%s)
  cd "$root"
  set +e
  mpirun -np "$SLURM_NTASKS" "$binary" -r "$checkpoint" -d "$segdir/output" \
    -t "$wallarg" job/problem_id="$name" mesh/numlevel="$level" \
    time/cfl_number=0.3 time/tlim=10000 time/nlim="$target" time/ncycle_out=100 \
    output1/dcycle=10 output2/dcycle="$hdf_interval" output4/dcycle=1000000 \
    nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
    nrfld/jacobian_check_each_cycle=false > "$segdir/run.log" 2>&1
  code=$?
  set -e
  elapsed=$(($(date +%s)-before))
  if (( code != 0 )); then
    echo "FAIL_APPLICATION job=$SLURM_JOB_ID start=$current code=$code log=$segdir/run.log" | tee "$run/status.txt"
    exit 1
  fi
  next="$segdir/output/$name.final.rst"
  hst="$segdir/output/$name.hst"
  [[ -s "$next" && -s "$hst" ]]
  after=$(python3 "$reader" "$next" --field cycle)
  [[ "$after" =~ ^[0-9]+$ && "$after" -gt "$current" ]]
  blocks=$(python3 "$reader" "$next" --field meshblocks)
  read -r simtime rho temp jeans mass divb lz < <(
    awk '!/^#/ && NF>35 {a=$1;b=$16;c=$20;d=$35;e=$23;f=$24;g=$25} END{print a,b,c,d,e,f,g}' "$hst")
  accepted_min=$(python3 - "$segdir/run.log" "$current" "$after" <<'PY'
import math,re,sys
text=open(sys.argv[1]).read()
a,b=map(int,sys.argv[2:])
vals=[(int(c),float(t)) for c,t in re.findall(r'\[WOR92_OPACITY_ACCEPTED\] cycle=(\d+) Tmin_K=([0-9.eE+-]+)',text)]
if len(vals)<b-a or any(not math.isfinite(t) or t<10 for _,t in vals):
    raise SystemExit('accepted temperature guard failed')
print(min(t for _,t in vals))
PY
  ) || { echo "FAIL_ACCEPTED_TEMPERATURE cycle=$current..$after" | tee "$run/status.txt"; exit 1; }
  grep -q '^FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 negative_results=0 zero_results=0 nonfinite_results=0$' "$segdir/run.log" \
    || { echo "FAIL_OPACITY cycle=$current..$after" | tee "$run/status.txt"; exit 1; }
  read -r injected_groups injection_sum < <(python3 - "$segdir/run.log" <<'PY'
import re,sys
s=open(sys.argv[1]).read()
x=re.findall(r'injected_groups=(\d+) required_injection_density_sum=([0-9.eE+-]+)',s)
print(sum(int(a) for a,b in x),sum(float(b) for a,b in x))
PY
  )
  reason=CONTINUE
  if ! python3 - "$rho" "$temp" "$jeans" "$mass" "$divb" <<'PY'
import math,sys
r,t,j,m,d=map(float,sys.argv[1:])
raise SystemExit(0 if all(map(math.isfinite,(r,t,j,m,d))) and r>0 and 0<t<60000 and j>=16 and m>0 else 1)
PY
  then reason=FAIL_PHYSICAL_GUARD; fi
  if (( injected_groups > 0 )); then reason=STOP_ENERGY_INJECTION; fi
  if [[ "$reason" == CONTINUE ]] && python3 - "$rho" "$temp" <<'PY'
import sys
r,t=map(float,sys.argv[1:])
raise SystemExit(0 if r>=0.04 and t>=40000 else 1)
PY
  then reason=SECOND_CORE_CANDIDATE; fi
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$SLURM_JOB_ID" "$segment" "$current" "$after" "$level" "$blocks" \
    "$simtime" "$rho" "$temp" "$jeans" "$mass" "$divb" "$lz" \
    "$accepted_min" "$injected_groups" "$injection_sum" "$elapsed" "$reason" >> "$run/progress.csv"
  echo "SEGMENT job=$SLURM_JOB_ID cycle=$current..$after level=$level rho=$rho T=$temp jeans=$jeans injected=$injected_groups reason=$reason" >> "$run/status.log"
  if [[ "$reason" == FAIL_* || "$reason" == STOP_ENERGY_INJECTION ]]; then
    echo "$reason cycle=$after checkpoint=$next previous=$checkpoint" | tee "$run/status.txt"
    exit 0
  fi
  printf '%s %s %s %s\n' "$after" "$level" "$((segment+1))" "$next" > "$run/state.txt.tmp"
  mv -f "$run/state.txt.tmp" "$run/state.txt"
  if [[ "$reason" == SECOND_CORE_CANDIDATE ]]; then
    echo "$reason cycle=$after checkpoint=$next previous=$checkpoint" | tee "$run/status.txt"
    exit 0
  fi
  current=$after; checkpoint=$next; segment=$((segment+1))
done
