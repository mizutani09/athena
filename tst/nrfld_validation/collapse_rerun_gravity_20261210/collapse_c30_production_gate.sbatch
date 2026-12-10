#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=collapse_c30_gate
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/production/c30-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
chain="$root/production"
output="$chain/output"
mkdir -p "$output" "$chain/provenance"
if [[ -s "$chain/state.txt" ]]; then
  echo 'SKIP production already initialized'; exit 0
fi
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
cd "$root"
{
  date -Is
  echo 'source_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  echo "job=$SLURM_JOB_ID ranks=$SLURM_NTASKS target_cycle=30"
  sha256sum athena_f173 athinput.collapse_c0 \
    data/eos/tomida_extended_nested.tab \
    data/opacity/semenov_optab_extended_rho_m1p2.h5 "$0"
  scontrol show job "$SLURM_JOB_ID"
} > "$chain/provenance/c30_job_${SLURM_JOB_ID}.txt"
mpirun -np "$SLURM_NTASKS" ./athena_f173 -i athinput.collapse_c0 \
  -d "$output" -t 00:12:00 \
  job/problem_id=collapse_rerun time/nlim=30 time/ncycle_out=1 \
  output2/dcycle=30 output4/dcycle=1000000 \
  > "$chain/c30_job_${SLURM_JOB_ID}.log" 2>&1
rst="$output/collapse_rerun.final.rst"
hst="$output/collapse_rerun.hst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
[[ -s "$rst" && -s "$hst" ]]
[[ $(python3 "$reader" "$rst" --field cycle) == 30 ]]
grep -q '^FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 ' "$chain/c30_job_${SLURM_JOB_ID}.log"
read -r rho temp jeans mass < <(awk '!/^#/ && NF>35 {a=$16;b=$20;c=$35;d=$23} END{print a,b,c,d}' "$hst")
python3 - "$rho" "$temp" "$jeans" "$mass" <<'PY'
import math,sys
r,t,j,m=map(float,sys.argv[1:])
assert all(map(math.isfinite,(r,t,j,m))) and r>0 and t>0 and j>=16 and m>0
PY
echo '30 2 1' > "$chain/state.txt.tmp"
mv -f "$chain/state.txt.tmp" "$chain/state.txt"
echo "PASS cycle=30 rho=$rho T=$temp jeans=$jeans restart=$rst" | tee "$chain/c30_status.txt"
