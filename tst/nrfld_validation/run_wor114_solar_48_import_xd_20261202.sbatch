#!/bin/bash
# Same-volume 48 km solar initialization screen; this is not a long-run replay.
# Source src/ tree: 7d54c743eab85a87f5642d145a41efc95d494a95.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=56
#SBATCH --ntasks-per-node=56
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor114_solar_48_import
#SBATCH --output=/work/mizutaniks/wor114/solar_48_import_%j.log
set -euo pipefail

root=/work/mizutaniks/wor114
source_dir=$root/source_solar_unified_candidate
solar_root=/work/mizutaniks/wor91
campaign=$solar_root/eos_material_20261120/refine_campaign_20261120/tallbox_test
fine=$campaign/closed_heat_refine_from96_20261130
seed=$fine/long48_352391/out/wor91_from96_48long_352391.final.rst
volume=$fine/initial48_from96_t118300.bin
old_binary=/home/mizutaniks/simulation/athena-wor91-96tofine-20261130/bin/athena
input=$campaign/athinput.hd3.tallbox_import_20261121
eos=$solar_root/eos_material_20261120/AthenaNataMaterialEosTable_solar_deep.tab
out=$root/solar_48_import_${SLURM_JOB_ID}
mkdir -p "$out"

source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so OMP_NUM_THREADS=1
unset ATHENA_PERFORMANCE_ENABLED ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT LD_PRELOAD || true

src_tree=$(cd "$source_dir" && tree=$(git write-tree) && git rev-parse "$tree:src")
test "$src_tree" = 7d54c743eab85a87f5642d145a41efc95d494a95
echo "$src_tree" > "$out/src_tree.txt"
sha256sum "$volume" "$seed" "$input" "$eos" "$solar_root/data/opacity_table_rhoT_3p0_6p3.h5" \
  "$old_binary" > "$out/inputs.sha256"
test "$(sha256sum "$old_binary" | cut -d' ' -f1)" = \
  3e71a12c95472a79d6368e0bb9ce173a9cf3ebfe98c97d3b5eaf53d33ebb1be5

cd "$source_dir"
python3 configure.py --prob=simple_convection_lhllc_fld --coord=cartesian \
  --eos=general/eos_table --flux=lhllc -nrmgfld -hdf5 -h5double -mpi \
  --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3 > "$out/configure.log" 2>&1
make -j8 > "$out/build.log" 2>&1
cp bin/athena "$out/athena_integrated"
sha256sum "$out/athena_integrated" > "$out/new_binary.sha256"

for mode in old new; do
  run=$out/$mode
  mkdir -p "$run/out"
  binary=$old_binary
  if [[ $mode == new ]]; then binary=$out/athena_integrated; fi
  cd "$solar_root"
  srun --mpi=pmi2 -N1 -n56 --ntasks-per-node=56 "$binary" \
    -i "$input" -d "$run/out" \
    "job/problem_id=wor114_${mode}_${SLURM_JOB_ID}" \
    "hydro/eos_file_name=$eos" hydro/dfloor=8e-4 \
    mesh/nx1=128 mesh/nx2=128 mesh/nx3=80 mesh/x3max=4.608 \
    meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
    mesh/refinement=none mesh/numlevel=1 \
    "problem/import_uniform_volume_file=$volume" \
    problem/bottom_bc_mode=reflective_heated \
    problem/bottom_heating_cgs=6.3e10 problem/PBND=235.97589 \
    problem/s_in_from_profile=false problem/s_in=1.6625e9 \
    problem/reconstruct_top_face_opacity=true problem/rad_top_alpha=0.56 \
    problem/refine_all_one_level=false nrfld/nr_threshold=5e-6 \
    output1/dt=1.0e-8 output1/next_time=0 \
    output7/dt=1.0e-8 output7/next_time=0 \
    output8/dt=1.0e-8 output8/next_time=0 \
    time/start_time=118300.00346957483 time/tlim=118301 time/nlim=1 time/ncycle_out=1 \
    > "$run/stdout.log" 2> "$run/stderr.log"
  grep -q 'Terminating on cycle limit' "$run/stdout.log"
  if grep -q 'FATAL ERROR' "$run/stdout.log" "$run/stderr.log"; then exit 1; fi
done

python3 "$source_dir/tst/nrfld_validation/compare_wor114_solar_matched.py" "$out"
touch "$out/complete"
