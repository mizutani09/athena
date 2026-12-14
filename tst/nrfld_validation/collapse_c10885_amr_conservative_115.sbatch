#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:20:00
#SBATCH --job-name=collapse_amr_conserve115
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/amr-conserve115-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
src="$root/opacity_gate/amr_energy_conserve_source"
checkpoint="$root/opacity_gate/cold_cell_20261214/pre/cold_pre.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/opacity_gate/amr_energy_conserve115_${SLURM_JOB_ID}"
mkdir -p "$job/output"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 10885 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_AMR_MHD_THERMAL_REMAP=1
export ATHENA_AMR_MHD_CONSERVE=1
export ATHENA_AMR_MHD_MIN_T=13.0
export ATHENA_AMR_MHD_REMAP_TRACE=1
cd "$root"
{
  date -Is
  sha256sum "$checkpoint" "$src/bin/athena" "$0" \
    "$root/data/eos/tomida_extended_nested.tab" \
    "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5"
  env | grep '^ATHENA_' | sort
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"
mpirun -np "$SLURM_NTASKS" "$src/bin/athena" -r "$checkpoint" \
  -d "$job/output" -t 00:18:00 \
  job/problem_id=amr_conserve115 mesh/numlevel=13 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=11000 time/ncycle_out=20 \
  output1/dcycle=1 output2/dcycle=100 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false > "$job/run.log" 2>&1
[[ $(python3 "$reader" "$job/output/amr_conserve115.final.rst" --field cycle) == 11000 ]]
grep '^FLD_OPACITY_DIAGNOSTICS ' "$job/run.log" | tail -1 > "$job/opacity.txt"
grep '^\[WOR92_OPACITY_ACCEPTED\]' "$job/run.log" > "$job/accepted.txt"
[[ $(wc -l < "$job/accepted.txt") -ge 115 ]]
echo PASS > "$job/status.txt"
