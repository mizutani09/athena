#!/bin/bash
# Diagnostic one-cycle A/B from the identical saved 48 km solar restart.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=56
#SBATCH --ntasks-per-node=56
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor117_solar_one
set -euo pipefail
root=/work/mizutaniks/wor117/publication_candidate_20261204
old=/work/mizutaniks/wor202/adaptive_ab_20261204/runs/solar_355453
new=$root/runs/solar_355764
out=$root/runs/solar_onecycle_${SLURM_JOB_ID}
mkdir -p "$out"
seed=/work/mizutaniks/wor91/eos_material_20261120/refine_campaign_20261120/tallbox_test/closed_heat_refine_from96_20261130/long48_352391/out/wor91_from96_48long_352391.final.rst
volume=/work/mizutaniks/wor91/eos_material_20261120/refine_campaign_20261120/tallbox_test/closed_heat_refine_from96_20261130/initial48_from96_t118300.bin
eos=/work/mizutaniks/wor91/eos_material_20261120/AthenaNataMaterialEosTable_solar_deep.tab
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
unset LD_PRELOAD ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT || true
source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
sha256sum "$seed" "$old/athena_base" "$new/build/bin/athena" \
  "$old/base/input.used" "$new/run/input.used" > "$out/sources.sha256"
for arm in base candidate; do
  run=$out/$arm
  mkdir -p "$run/out"
  ln -s /work/mizutaniks/wor91/data "$run/data"
  cp "$old/base/input.used" "$run/input.used"
  binary=$old/athena_base
  if [[ $arm == candidate ]]; then binary=$new/build/bin/athena; fi
  cd "$run"
  /usr/bin/time -f 'wall_seconds=%e\nmax_rss_kib=%M' -o resources.txt \
    srun --mpi=pmi2 -N1 -n 56 --ntasks-per-node=56 \
      "$binary" -r "$seed" -i input.used -d out \
      "job/problem_id=wor117_solar_one_${arm}_${SLURM_JOB_ID}" \
      time/tlim=1e99 time/nlim=13843 time/ncycle_out=13843 \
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
      output1/dt=-1 output1/dcycle=1 \
      output2/dt=-1 output2/dcycle=0 output3/dt=-1 output3/dcycle=0 \
      output4/dt=-1 output4/dcycle=0 output5/dt=-1 output5/dcycle=0 \
      output6/dt=-1 output6/dcycle=0 output7/dt=-1 output7/dcycle=0 \
      output8/dt=-1 output8/dcycle=0 \
      output9/dcycle=13843 output10/dcycle=13843 \
      > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  sha256sum input.used out/*.athdf out/*.hst > "$run/outputs.sha256"
done
touch "$out/complete"
echo "WOR117_SOLAR_ONE_COMPLETE $out"
