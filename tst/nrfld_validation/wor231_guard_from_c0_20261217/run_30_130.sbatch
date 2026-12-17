#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=32
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=w231_guard_130
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/guard_from_c0_20261217/slurm-30-130-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
gate="$root/guard_from_c0_20261217"
run="$gate/first_100"
binary="$root/opacity_gate/wor231_wor216_guard_ready_source_20261217/bin/athena"
restart="$gate/pilot/output/collapse_guard.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
mkdir -p "$run/output"
[[ -s "$gate/pilot/status.txt" && -s "$restart" ]]
[[ $(python3 "$reader" "$restart" --field cycle) == 30 ]]
[[ $(sha256sum "$binary" | cut -d' ' -f1) == debfd188cf95e8bb067e245daec5c3b425a26827adb9c488ce38347fb206ab97 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_AMR_MHD_CONSERVE=1 ATHENA_AMR_MHD_MIN_T=13.0
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
unset ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION
{
 date -Is
 sha256sum "$binary" "$restart" "$0"
 env | grep '^ATHENA_' | sort
 scontrol show job "$SLURM_JOB_ID"
} > "$run/provenance_$SLURM_JOB_ID.txt"
cd "$root"
mpirun -np "$SLURM_NTASKS" "$binary" -r "$restart" -d "$run/output" -t 00:27:00 job/problem_id=collapse_guard mesh/numlevel=11 time/cfl_number=0.3 time/tlim=10000 time/nlim=130 time/ncycle_out=100 output1/dcycle=1 output2/dcycle=100 output4/dcycle=1000000 > "$run/run.log" 2>&1
rst="$run/output/collapse_guard.final.rst"
hst="$run/output/collapse_guard.hst"
[[ -s "$rst" && -s "$hst" ]]
[[ $(python3 "$reader" "$rst" --field cycle) == 130 ]]
grep -q '^\[SCHUR_DRIVER\].*post_schur_smooth=0' "$run/run.log"
! grep -Eq 'FATAL ERROR|Newton-Raphson solve failed|^\[NR_TANGENTIAL_FULL_RETRY\]' "$run/run.log"
grep -q '^FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 negative_results=0 zero_results=0 nonfinite_results=0' "$run/run.log"
python3 - "$run/run.log" "$hst" <<'PY'
import math,sys
log=open(sys.argv[1]).read()
assert sum(x.startswith('[NR] status=converged') for x in log.splitlines()) >= 100
rows=[list(map(float,x.split())) for x in open(sys.argv[2]) if x.strip() and not x.startswith('#')]
assert rows and all(math.isfinite(v) for v in rows[-1])
a=rows[-1]
assert a[15]>0 and a[19]>0 and a[22]>0 and a[34]>=16
PY
echo 'PASS c30..130 guard post0' > "$run/status.txt"
