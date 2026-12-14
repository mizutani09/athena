#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:10:00
#SBATCH --job-name=collapse_amr_ledger
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/amr-ledger-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
source_dir="$root/opacity_gate/amr_energy_ledger_source"
checkpoint="$root/opacity_gate/cold_cell_20261214/pre/cold_pre.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/opacity_gate/amr_energy_ledger_${SLURM_JOB_ID}"
mkdir -p "$job/output"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 10885 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_AMR_MHD_THERMAL_REMAP=1
export ATHENA_AMR_MHD_REMAP_TRACE=1
cd "$source_dir"
make -j16 > "$job/build.log" 2>&1
sha256sum src/mesh/mesh_refinement.cpp bin/athena "$checkpoint" "$0" > "$job/provenance.sha256"
cd "$root"
mpirun -np "$SLURM_NTASKS" "$source_dir/bin/athena" -r "$checkpoint" \
  -d "$job/output" -t 00:07:00 \
  job/problem_id=amr_energy_ledger mesh/numlevel=13 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=10886 \
  output1/dcycle=1 output2/dcycle=100 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false > "$job/run.log" 2>&1
[[ $(python3 "$reader" "$job/output/amr_energy_ledger.final.rst" --field cycle) == 10886 ]]
grep '^\[AMR_MHD_REMAP_LEDGER\]' "$job/run.log" > "$job/ledger.txt"
[[ $(wc -l < "$job/ledger.txt") == 8 ]]
echo PASS > "$job/status.txt"
