#!/bin/bash
# Diagnose restart-read and fixed-flux contributions to WOR-114 solar A/B.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:10:00
#SBATCH --job-name=wor114_solar_isolate
#SBATCH --output=/work/mizutaniks/wor114/solar_isolate_%j.log
set -euo pipefail

root=/work/mizutaniks/wor114
solar_root=/work/mizutaniks/wor91
campaign=$solar_root/eos_material_20261120/refine_campaign_20261120/tallbox_test
seed=$campaign/supply_compare_20261126/closed_solar_long5_350493/out/wor91_tall96_closed_solar_350493.final.rst
old_binary=/home/mizutaniks/simulation/athena-wor91-tallbox-20261121/bin/athena
new_binary=$root/solar_matched_351892/athena_integrated
input=$campaign/athinput.hd3.tallbox_import_20261121
eos=$solar_root/eos_material_20261120/AthenaNataMaterialEosTable_solar_deep.tab
out=$root/solar_isolate_${SLURM_JOB_ID}
mkdir -p "$out"
test "$(sha256sum "$new_binary" | cut -d' ' -f1)" = \
  "$(cut -d' ' -f1 "$root/solar_matched_351892/new_binary.sha256")"
test "$(sha256sum "$old_binary" | cut -d' ' -f1)" = \
  3e1769a43310ecb80f4d5fa471e1e3f31d394773853b87263a35a81d6c77a4fe

source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so OMP_NUM_THREADS=1
unset ATHENA_PERFORMANCE_ENABLED ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT LD_PRELOAD || true

run_case() {
  local mode=$1 limit=$2 fixed=$3 binary=$old_binary
  if [[ $mode == new* ]]; then binary=$new_binary; fi
  local run=$out/$mode
  mkdir -p "$run/out"
  cd "$solar_root"
  srun --mpi=pmi2 -N1 -n32 --ntasks-per-node=32 "$binary" \
    -r "$seed" -i "$input" -d "$run/out" \
    "job/problem_id=wor114_${mode}_${SLURM_JOB_ID}" \
    "hydro/eos_file_name=$eos" hydro/dfloor=8e-4 \
    mesh/nx3=40 mesh/x3max=4.608 \
    meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
    mesh/refinement=none mesh/numlevel=1 \
    problem/bottom_bc_mode=reflective_heated \
    problem/bottom_heating_cgs=6.3e10 problem/PBND=235.97589 \
    problem/s_in_from_profile=false problem/s_in=1.6625e9 \
    problem/reconstruct_top_face_opacity=true problem/rad_top_alpha=0.56 \
    problem/refine_all_one_level=false \
    "problem/exact_bottom_radiative_flux=$fixed" \
    nrfld/nr_threshold=5e-6 \
    output1/dt=1.0e-8 output1/next_time=0 \
    output7/dt=1.0e-8 output7/next_time=0 \
    output8/dt=1.0e-8 output8/next_time=0 \
    time/tlim=113216 "time/nlim=$limit" time/ncycle_out=1 \
    > "$run/stdout.log" 2> "$run/stderr.log"
  grep -q 'Terminating on cycle limit' "$run/stdout.log"
  if grep -q 'FATAL ERROR' "$run/stdout.log" "$run/stderr.log"; then exit 1; fi
}

run_case old_init 370590 true
run_case new_init 370590 true
run_case old_noflux 370591 false
run_case new_noflux 370591 false
touch "$out/complete"
