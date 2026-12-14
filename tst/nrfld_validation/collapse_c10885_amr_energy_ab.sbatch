#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:15:00
#SBATCH --job-name=collapse_amr_energy_ab
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/amr-energy-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
source_dir="$root/opacity_gate/amr_energy_source"
checkpoint="$root/opacity_gate/cold_cell_20261214/pre/cold_pre.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
job="$root/opacity_gate/amr_energy_ab_${SLURM_JOB_ID}"
mkdir -p "$job/baseline" "$job/candidate"
[[ $(python3 "$reader" "$checkpoint" --field cycle) == 10885 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
cd "$root"
{
  date -Is
  echo 'purpose=matched baseline versus opt-in MHD AMR thermal remap c10885 to c10887'
  echo 'source_base=f173246c045a6bab40d7fb602157be3df23f40e0'
  sha256sum "$checkpoint" "$root/athena_f173" \
    "$source_dir/src/mesh/mesh_refinement.cpp" \
    "$source_dir/src/mesh/mesh_refinement.hpp" \
    "$source_dir/src/mesh/amr_loadbalance.cpp" "$0"
  scontrol show job "$SLURM_JOB_ID"
} > "$job/provenance.txt"
make -C "$source_dir" -j16 > "$job/build.log" 2>&1
sha256sum "$source_dir/bin/athena" >> "$job/provenance.txt"
for variant in baseline candidate; do
  if [[ $variant == baseline ]]; then
    binary="$root/athena_f173"
    unset ATHENA_AMR_MHD_THERMAL_REMAP || true
    unset ATHENA_AMR_MHD_REMAP_TRACE || true
  else
    binary="$source_dir/bin/athena"
    export ATHENA_AMR_MHD_THERMAL_REMAP=1
    export ATHENA_AMR_MHD_REMAP_TRACE=1
  fi
  mpirun -np "$SLURM_NTASKS" "$binary" -r "$checkpoint" \
    -d "$job/$variant" -t 00:04:00 \
    job/problem_id="$variant" mesh/numlevel=13 \
    time/cfl_number=0.3 time/tlim=10000 time/nlim=10887 time/ncycle_out=1 \
    output1/dcycle=1 output2/dcycle=1 output4/dcycle=1000000 \
    nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
    nrfld/jacobian_check_each_cycle=false > "$job/$variant.log" 2>&1
  [[ $(python3 "$reader" "$job/$variant/$variant.final.rst" --field cycle) == 10887 ]]
  grep '^\[WOR92_OPACITY_ACCEPTED\]' "$job/$variant.log" > "$job/$variant.accepted.txt"
  grep '^FLD_OPACITY_DIAGNOSTICS ' "$job/$variant.log" > "$job/$variant.opacity.txt"
done
echo 'PASS both variants reached c10887' > "$job/status.txt"
