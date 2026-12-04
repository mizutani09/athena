#!/bin/bash
# WOR-202: matched publication restart A/B, submitted with WOR202_CASE=collapse|solar.
# Source snapshots: base 53bf2ee178cc; adaptive 5032b1761337.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor202_matched_debug
#SBATCH --output=/work/mizutaniks/wor202/adaptive_ab_20261204/%x_%j.log
set -euo pipefail

case_name=${WOR202_CASE:?Set WOR202_CASE to collapse or solar}
root=/work/mizutaniks/wor202/adaptive_ab_20261204
out=$root/runs/${case_name}_matched_debug_${SLURM_JOB_ID}
mkdir -p "$out"
echo "$out" > "$root/latest_${case_name}_matched_debug.txt"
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
  table_data=/work/mizutaniks/wor183/source_collapse_mgfast_min5/data
  ranks=64
  start_cycle=2400
  cycles=${WOR202_CYCLES:-4}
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
  table_data=$solar_root/data
  ranks=56
  start_cycle=13842
  cycles=${WOR202_CYCLES:-30}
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
else
  echo "Invalid WOR202_CASE=$case_name" >&2
  exit 2
fi

target_cycle=$((start_cycle+cycles))
test -f "$seed" && test -f "$input"
sha256sum "$seed" "$input" > "$out/inputs.sha256"
printf 'case=%s\nstart_cycle=%s\ncycles=%s\ntarget_cycle=%s\nranks=%s\n' \
  "$case_name" "$start_cycle" "$cycles" "$target_cycle" "$ranks" \
  > "$out/run_manifest.txt"
printf 'arms=%s\n' "${WOR202_ARMS:-base_a adaptive_off_a adaptive_on_a}" \
  >> "$out/run_manifest.txt"
env | grep -E '^(ATHENA_[^=]*|I_MPI_PMI_LIBRARY|OMP_NUM_THREADS)=' | sort \
  > "$out/environment.txt" || true

if [[ -n ${WOR202_REUSE_BINARIES:-} ]]; then
  for source_arm in base adaptive; do
    cp "$WOR202_REUSE_BINARIES/athena_${source_arm}" "$out/athena_${source_arm}"
    sha256sum "$out/athena_${source_arm}" >> "$out/binaries.sha256"
  done
  printf 'reused_from=%s\n' "$WOR202_REUSE_BINARIES" >> "$out/run_manifest.txt"
else
  for source_arm in base adaptive; do
    source_dir=$root/${source_arm}_${case_name}
    cd "$source_dir"
    rm -rf obj bin
    python3 configure.py "${config[@]}" > "$out/configure_${source_arm}.log" 2>&1
    if [[ $case_name == collapse ]]; then
      # The pinned source has table-MHD floor exceptions inside an omp simd
      # region. Intel's -qopenmp-simd rejects a throw there; apply the same
      # compile-only flag change to both A/B arms, without changing source.
      sed -i 's/ -qopenmp-simd//g' Makefile
    fi
    make -j8 > "$out/build_${source_arm}.log" 2>&1
    cp bin/athena "$out/athena_${source_arm}"
    sha256sum "$out/athena_${source_arm}" >> "$out/binaries.sha256"
  done
fi

for arm in ${WOR202_ARMS:-base_a adaptive_off_a adaptive_on_a}; do
  case "$arm" in base_*|adaptive_on_*|adaptive_off_*) ;; *) echo "Invalid arm: $arm" >&2; exit 2 ;; esac
  run=$out/$arm
  mkdir -p "$run/out"
  ln -s "$table_data" "$run/data"
  cp "$input" "$run/input.used"
  awk '{ print; if ($1 == "nr_threshold") { print "nr_backward_stagnation_retry = true"; print "nr_backward_stagnation_ratio = 0.95"; print "nr_backward_stagnation_count = 2"; } }' "$run/input.used" > "$run/input.matched"
  mv "$run/input.matched" "$run/input.used"
  test "$(grep -c '^nr_backward_stagnation_retry = true' "$run/input.used")" = 1
  cat >> "$run/input.used" <<EOF

<performance>
enabled = true
warmup = 0
EOF
  if [[ $arm == adaptive_off_* ]]; then
    sed -i 's/^nr_backward_stagnation_retry = true$/nr_backward_stagnation_retry = false/' \
      "$run/input.used"
    grep -q '^nr_backward_stagnation_retry = false' "$run/input.used"
  fi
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
  binary=$out/athena_base
  if [[ $arm != base_* ]]; then binary=$out/athena_adaptive; fi
  cd "$run"
  /usr/bin/time -f 'wall_seconds=%e\nmax_rss_kib=%M' -o resources.txt \
    srun --mpi=pmi2 --cpu-bind=cores --distribution=block:block -N1 -n "$ranks" --ntasks-per-node="$ranks" \
      "$binary" -r "$seed" -i input.used -d out \
      "job/problem_id=wor202_${case_name}_${arm}_${SLURM_JOB_ID}" \
      time/tlim=1e99 "time/nlim=$target_cycle" "time/ncycle_out=$target_cycle" \
      "${extra_args[@]}" > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  if grep -qE 'FATAL ERROR|accepted_relaxed|backward_retry_gate_failed' \
      stdout.log stderr.log; then
    echo "Unexpected solver status in $arm" >&2
    exit 1
  fi
  sha256sum "$run/input.used" >> "$out/run_inputs.sha256"
done

for arm in ${WOR202_ARMS:-base_a adaptive_off_a adaptive_on_a}; do
  test -f "$out/$arm/out/performance_rank0.json"
done
touch "$out/complete"
echo "WOR202_AB_COMPLETE $out"
