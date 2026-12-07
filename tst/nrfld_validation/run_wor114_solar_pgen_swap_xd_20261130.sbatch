#!/bin/bash
# Diagnostic only: current unified solver with the old WOR-91 solar pgen.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:10:00
#SBATCH --job-name=wor114_pgen_swap
#SBATCH --output=/work/mizutaniks/wor114/solar_pgen_swap_%j.log
set -euo pipefail

root=/work/mizutaniks/wor114
candidate=$root/source_solar_unified_candidate
old_source=/home/mizutaniks/simulation/athena-wor91-tallbox-20261121
solar_root=/work/mizutaniks/wor91
campaign=$solar_root/eos_material_20261120/refine_campaign_20261120/tallbox_test
seed=$campaign/supply_compare_20261126/closed_solar_long5_350493/out/wor91_tall96_closed_solar_350493.final.rst
input=$campaign/athinput.hd3.tallbox_import_20261121
eos=$solar_root/eos_material_20261120/AthenaNataMaterialEosTable_solar_deep.tab
out=$root/solar_pgen_swap_${SLURM_JOB_ID}
mkdir -p "$out"

source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so OMP_NUM_THREADS=1
unset ATHENA_PERFORMANCE_ENABLED ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT LD_PRELOAD || true

source_tree=$(cd "$candidate" && tree=$(git write-tree) && git rev-parse "$tree:src")
test "$source_tree" = fd6d725904a98398c44295ec9eae944fac9374b8
echo "$source_tree" > "$out/solver_source_tree.txt"
rsync -a --exclude=.git "$candidate/" "$out/source/"
cp "$old_source/src/pgen/simple_convection_lhllc_fld.cpp" \
  "$out/source/src/pgen/simple_convection_lhllc_fld.cpp"
touch "$out/source/src/pgen/simple_convection_lhllc_fld.cpp"
sha256sum "$old_source/src/pgen/simple_convection_lhllc_fld.cpp" \
  "$out/source/src/pgen/simple_convection_lhllc_fld.cpp" \
  "$seed" "$input" > "$out/inputs.sha256"
cd "$out/source"
make -j8 > "$out/build.log" 2>&1
cp bin/athena "$out/athena_pgen_swap"
sha256sum "$out/athena_pgen_swap" > "$out/binary.sha256"

mkdir -p "$out/run/out"
cd "$solar_root"
srun --mpi=pmi2 -N1 -n32 --ntasks-per-node=32 "$out/athena_pgen_swap" \
  -r "$seed" -i "$input" -d "$out/run/out" \
  "job/problem_id=wor114_pgen_swap_${SLURM_JOB_ID}" \
  "hydro/eos_file_name=$eos" hydro/dfloor=8e-4 \
  mesh/nx3=40 mesh/x3max=4.608 \
  meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
  mesh/refinement=none mesh/numlevel=1 \
  problem/bottom_bc_mode=reflective_heated \
  problem/bottom_heating_cgs=6.3e10 problem/PBND=235.97589 \
  problem/s_in_from_profile=false problem/s_in=1.6625e9 \
  problem/reconstruct_top_face_opacity=true problem/rad_top_alpha=0.56 \
  problem/refine_all_one_level=false problem/exact_bottom_radiative_flux=true \
  nrfld/nr_threshold=5e-6 \
  output1/dt=1.0e-8 output1/next_time=0 \
  output7/dt=1.0e-8 output7/next_time=0 \
  output8/dt=1.0e-8 output8/next_time=0 \
  time/tlim=113216 time/nlim=370591 time/ncycle_out=1 \
  > "$out/run/stdout.log" 2> "$out/run/stderr.log"
grep -q 'Terminating on cycle limit' "$out/run/stdout.log"
if grep -q 'FATAL ERROR' "$out/run/stdout.log" "$out/run/stderr.log"; then exit 1; fi
touch "$out/complete"
