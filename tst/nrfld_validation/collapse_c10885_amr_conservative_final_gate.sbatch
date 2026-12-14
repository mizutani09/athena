#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:10:00
#SBATCH --job-name=collapse_amr_finalgate
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/amr-finalgate-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
src="$root/opacity_gate/amr_energy_conserve_final_source"
checkpoint="$root/opacity_gate/cold_cell_20261214/pre/cold_pre.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/opacity_gate/amr_energy_conserve_finalgate_${SLURM_JOB_ID}"
mkdir -p "$job/output"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 10885 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_AMR_MHD_CONSERVE=1
export ATHENA_AMR_MHD_MIN_T=13.0
export ATHENA_AMR_MHD_REMAP_TRACE=1
cd "$src"
make -j16 > "$job/build.log" 2>&1
sha256sum src/mesh/mesh_refinement.cpp bin/athena "$checkpoint" "$0" \
  > "$job/provenance.sha256"
cd "$root"
mpirun -np "$SLURM_NTASKS" "$src/bin/athena" -r "$checkpoint" \
  -d "$job/output" -t 00:07:00 \
  job/problem_id=amr_conserve_finalgate mesh/numlevel=13 \
  time/cfl_number=0.3 time/tlim=10000 time/nlim=10887 \
  output1/dcycle=1 output2/dcycle=1 output4/dcycle=1000000 \
  nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
  nrfld/jacobian_check_each_cycle=false > "$job/run.log" 2>&1
[[ $(python3 "$reader" "$job/output/amr_conserve_finalgate.final.rst" --field cycle) == 10887 ]]
grep '^\[AMR_MHD_CONSERVATIVE_REMAP\]' "$job/run.log" > "$job/remap.txt"
grep '^FLD_OPACITY_DIAGNOSTICS ' "$job/run.log" | tail -1 > "$job/opacity.txt"
echo PASS > "$job/status.txt"
