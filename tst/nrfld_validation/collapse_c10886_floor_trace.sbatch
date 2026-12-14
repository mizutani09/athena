#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:15:00
#SBATCH --job-name=collapse_floor_trace
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/floor-trace-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
source_dir="$root/opacity_gate/cold_floor_source"
checkpoint="$root/opacity_gate/cold_cell_20261214/pre/cold_pre.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/opacity_gate/floor_trace_${SLURM_JOB_ID}"
mkdir -p "$job/output"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 10885 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_COLD_FLOOR_TRACE=1
{
  date -Is
  echo 'purpose=trace hydro primitive-recovery temperature floor near positive-z 50 AU'
  sha256sum "$checkpoint" "$source_dir/src/eos/general/general_mhd.cpp" "$0"
  git -C "$source_dir" rev-parse HEAD
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"
make -C "$source_dir" -j16 > "$job/build.log" 2>&1
sha256sum "$source_dir/bin/athena" >> "$job/provenance.txt"
cd "$root"
mpirun -np "$SLURM_NTASKS" "$source_dir/bin/athena" -r "$checkpoint" \
  -d "$job/output" -t 00:05:00 \
  job/problem_id=cold_floor_trace mesh/numlevel=13 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=10886 time/ncycle_out=1 \
  output1/dcycle=1 output2/dcycle=1000000 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false > "$job/run.log" 2>&1
[[ $(python3 "$reader" "$job/output/cold_floor_trace.final.rst" --field cycle) == 10886 ]]
grep '^\[COLD_FLOOR\]' "$job/run.log" > "$job/floor_events.txt" || true
echo 'PASS c10886 floor trace' > "$job/status.txt"
