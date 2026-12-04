#!/bin/bash
# Short saved-restart gate for the WOR-117 candidate. Submit with
# sbatch --export=ALL,WOR117_CASE=collapse|solar,WOR117_ROOT=/work/... script
# Source at $WOR117_ROOT/source must be an archive of $WOR117_SOURCE_COMMIT.
# This script only writes beneath $WOR117_ROOT/runs/$case_$SLURM_JOB_ID.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor117_gate
set -euo pipefail

case_name=${WOR117_CASE:?Choose collapse or solar}
root=${WOR117_ROOT:?Set independent WOR117_ROOT}
source_commit=${WOR117_SOURCE_COMMIT:-07a56f059cef8e60bbd9589ed574e3636e6fc353}
src_tree=${WOR117_SRC_TREE:-746a47b858197419a21ad9662da3c6f3a92b5487}
source_dir=$root/source
out=$root/runs/${case_name}_${SLURM_JOB_ID}
mkdir -p "$out/build" "$out/run/out"
test -f "$source_dir/configure.py"
cp -a "$source_dir"/. "$out/build"/
cd "$out/build"
printf 'source_commit=%s\nsrc_tree=%s\n' "$source_commit" "$src_tree" \
  > "$out/manifest.txt"
printf '%s\n' \
  "case=$case_name" "job_id=$SLURM_JOB_ID" >> "$out/manifest.txt"
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
unset LD_PRELOAD ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT || true
source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1

if [[ $case_name == collapse ]]; then
  module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
  seed=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/paper_amr12_v2/long_job_344378/output/paper_B32_amr12_v2.final.rst
  input=/work/mizutaniks/wor183/source_collapse_mgfast_min5/inputs/radiation/athinput.protostellar_firstcore_tabular_v1
  data_dir=/work/mizutaniks/wor183/source_collapse_mgfast_min5/data
  ranks=64; start_cycle=2400; cycles=30
  config=(--prob=protostellar_core_fld --coord=cartesian --eos=general/eos_table
    -b --grav=mg -nrmgfld --flux=hlld_fld --nscalars=1 -hdf5 -h5double -mpi
    --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
  export ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE=1
  export ATHENA_NRFLD_CONSERVATIVE_SHARED_COEFF=1
  export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
  export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
  export ATHENA_NRFLD_EXPERIMENTAL_VARIABLE_LIMITER=1
  export ATHENA_NRFLD_EXPERIMENTAL_COUPLED=1
  export ATHENA_NRFLD_EXPERIMENTAL_REGRID=1
  export ATHENA_NRFLD_CONSERVATIVE_DIFFERENCE_JV=0
  export ATHENA_WOR92_INEXACT_TRUE_CAP=1e-7
  export ATHENA_WOR92_INEXACT_STAGNATION_RATIO=0.9
  export ATHENA_WOR92_CENTERED_FACE_TRIAL=1
  export ATHENA_WOR92_POSITIVE_NR_GHOST=2
  extra_args=(mesh/numlevel=12 time/cfl_number=0.3 time/xorder=2
    nrfld/fgmres_threshold=2e-8 nrfld/fgmres_restart=40
    nrfld/fgmres_max_iterations=300 nrfld/fgmres_mg_vcycles=2
    output1/dt=-1 output1/dcycle=1
    output2/dt=-1 output2/dcycle="$cycles"
    output3/dt=-1 output3/dcycle="$cycles")
  for n in 4 5 6; do extra_args+=("output${n}/dt=-1" "output${n}/dcycle=0"); done
  table_files=("$data_dir/eos/protostellar_tomida2015_material.tab"
    "$data_dir/opacity/protostellar_semenov2003_nrm_c_a.h5")
elif [[ $case_name == solar ]]; then
  module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
  module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
  solar_root=/work/mizutaniks/wor91
  campaign=$solar_root/eos_material_20261120/refine_campaign_20261120/tallbox_test
  fine=$campaign/closed_heat_refine_from96_20261130
  seed=$fine/long48_352391/out/wor91_from96_48long_352391.final.rst
  volume=$fine/initial48_from96_t118300.bin
  input=$campaign/athinput.hd3.tallbox_import_20261121
  eos=$solar_root/eos_material_20261120/AthenaNataMaterialEosTable_solar_deep.tab
  data_dir=$solar_root/data
  ranks=56; start_cycle=13842; cycles=30
  config=(--prob=simple_convection_lhllc_fld --coord=cartesian
    --eos=general/eos_table --flux=lhllc -nrmgfld -hdf5 -h5double -mpi
    --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
  extra_args=("hydro/eos_file_name=$eos" hydro/dfloor=8e-4
    mesh/nx1=128 mesh/nx2=128 mesh/nx3=80 mesh/x3max=4.608
    meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8
    mesh/refinement=none mesh/numlevel=1
    "problem/import_uniform_volume_file=$volume"
    problem/bottom_bc_mode=reflective_heated
    problem/bottom_heating_cgs=6.3e10 problem/PBND=235.97589
    problem/s_in_from_profile=false problem/s_in=1.6625e9
    problem/reconstruct_top_face_opacity=true problem/rad_top_alpha=0.56
    problem/refine_all_one_level=false nrfld/nr_threshold=5e-6
    output1/dt=-1 output1/dcycle=1)
  for n in 2 3 4 5 6 7 8; do
    extra_args+=("output${n}/dt=-1" "output${n}/dcycle=0")
  done
  table_files=("$eos" "$data_dir/opacity_table_rhoT_3p0_6p3.h5" "$volume")
else
  echo "Invalid WOR117_CASE=$case_name" >&2; exit 2
fi

test -f "$seed" && test -f "$input"
for file in "${table_files[@]}"; do test -f "$file"; done
sha256sum "$seed" "$input" "${table_files[@]}" > "$out/inputs.sha256"
module list > "$out/modules.txt" 2>&1
env | grep -E '^(ATHENA_[^=]*|I_MPI_PMI_LIBRARY|OMP_NUM_THREADS)=' | sort \
  > "$out/environment.txt" || true
printf 'start_cycle=%s\ncycles=%s\ntarget_cycle=%s\nranks=%s\n' \
  "$start_cycle" "$cycles" "$((start_cycle+cycles))" "$ranks" >> "$out/manifest.txt"
python3 configure.py "${config[@]}" > "$out/configure.log" 2>&1
if [[ $case_name == collapse ]]; then
  # Same compile-only workaround used for the historical Intel build.
  sed -i 's/ -qopenmp-simd//g' Makefile
fi
sha256sum Makefile > "$out/makefile.sha256"
make -j8 > "$out/build.log" 2>&1
sha256sum bin/athena > "$out/binary.sha256"

run=$out/run
ln -s "$data_dir" "$run/data"
cp "$input" "$run/input.used"
target_cycle=$((start_cycle+cycles))
if [[ $case_name == solar ]]; then
  cat >> "$run/input.used" <<EOF

<output9>
file_type = hdf5
id = prim_full
variable = prim
dcycle = $target_cycle
dt = -1

<output10>
file_type = hdf5
id = uov_full
variable = uov
dcycle = $target_cycle
dt = -1
EOF
fi
sha256sum "$run/input.used" > "$out/effective_input.sha256"
printf '%q ' "${extra_args[@]}" > "$out/command_arguments.txt"
cd "$run"
/usr/bin/time -f 'wall_seconds=%e\nmax_rss_kib=%M' -o resources.txt \
  srun --mpi=pmi2 -N1 -n "$ranks" --ntasks-per-node="$ranks" \
    "$out/build/bin/athena" -r "$seed" -i input.used -d out \
    "job/problem_id=wor117_${case_name}_${SLURM_JOB_ID}" \
    time/tlim=1e99 "time/nlim=$target_cycle" "time/ncycle_out=$target_cycle" \
    "${extra_args[@]}" > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
if grep -qE 'FATAL ERROR|accepted_relaxed|backward_retry_gate_failed' stdout.log stderr.log; then
  echo 'Unexpected solver status' >&2; exit 1
fi
sha256sum out/*.athdf out/*.hst > "$out/outputs.sha256"
touch "$out/complete"
echo "WOR117_GATE_COMPLETE $out"
