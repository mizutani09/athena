#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=collapse_c30_restart_gate
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/restart_gate/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
checkpoint="$root/production/output/collapse_rerun.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/restart_gate/job_${SLURM_JOB_ID}"
mkdir -p "$job/output"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 30 ]]
[[ $(python3 "$reader" "$checkpoint" --field meshblocks) == 120 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
cd "$root"
{
  date -Is
  echo 'source_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  echo 'purpose=read-only c30 restart AMR level11 gate, no production mutation'
  sha256sum athena_f173 "$checkpoint" data/eos/tomida_extended_nested.tab \
    data/opacity/semenov_optab_extended_rho_m1p2.h5 "$0"
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"
mpirun -np "$SLURM_NTASKS" "$root/athena_f173" -r "$checkpoint" \
  -d "$job/output" -t 00:12:00 \
  job/problem_id=restart_gate mesh/numlevel=11 time/nlim=40 \
  output1/dcycle=1 output2/dcycle=10 output4/dcycle=1000000 \
  > "$job/run.log" 2>&1
rst="$job/output/restart_gate.final.rst"
[[ -s "$rst" && $(python3 "$reader" "$rst" --field cycle) == 40 ]]
grep -q '^FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0 ' "$job/run.log"
echo 'PASS cycle=40' > "$job/status.txt"
