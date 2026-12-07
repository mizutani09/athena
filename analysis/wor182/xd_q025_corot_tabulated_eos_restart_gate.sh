#!/bin/bash
#SBATCH --partition=M-test-a
#SBATCH --nodes=3
#SBATCH --ntasks=168
#SBATCH --ntasks-per-node=56
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor182_tab_cont
#SBATCH --output=/work/mizutaniks/wor182/tabulated_eos_continue_%j.out

set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1
module load hdf5-parallel/1.14.5
export SLURM_MPI_TYPE=pmi2
export LD_LIBRARY_PATH=/lib64:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
ulimit -c 0

repository=${WOR182_REPOSITORY:-$HOME/simulation/athena-wor182-tabulated-eos-simd}
athena_binary=${WOR182_ATHENA_BINARY:-bin/athena}
expected_athena_sha256=${WOR182_ATHENA_SHA256:-}
restart=${WOR182_RESTART:-/work/mizutaniks/wor182/q025_corot_tabulated_eos_347871/mesa_scf_rsg_corecut7p00_q025_corot_fld4wz_l4_tabulated.final.rst}
input=${WOR182_INPUT:-inputs/rsg/athinput.mesa_scf_rsg_corecut7p00_q025_corot_fld4wz_l4_tabulated}
preflight_job=${WOR182_PREFLIGHT_JOB:-}
# A restart already carries the complete ParameterInput used to construct its
# mesh and problem.  Loading the generic input file again can replace mesh
# dimensions or problem parameters and makes non-default reduced meshes look
# like broken restart files.  Keep overlays opt-in for deliberate migrations.
restart_input_overlay=${WOR182_RESTART_INPUT_OVERLAY:-false}
restart_independent_io=${WOR182_RESTART_INDEPENDENT_IO:-false}
model_tag=${WOR182_MODEL_TAG:-q025_corot}
target_time=${WOR182_TARGET_TIME:-0.1}
cfl=${WOR182_CFL:-0.2}
nlim=${WOR182_NLIM:--1}
integrator=${WOR182_INTEGRATOR:-rk4}
xorder=${WOR182_XORDER:-4wz}
restart_dcycle=${WOR182_RESTART_DCYCLE:-100}
history_dcycle=${WOR182_HISTORY_DCYCLE:-1}
slice_output_dt=${WOR182_SLICE_OUTPUT_DT:--1}
positivity_arguments=()
if [[ -n ${WOR182_EXPLICIT_POSITIVITY_DIAGNOSTICS+x} ]]; then
  positivity_arguments+=(fld/explicit_positivity_diagnostics="$WOR182_EXPLICIT_POSITIVITY_DIAGNOSTICS")
fi
fgmres_threshold=${WOR182_FGMRES_THRESHOLD:-1.0e-4}
fgmres_restart=${WOR182_FGMRES_RESTART:-20}
fgmres_max_iterations=${WOR182_FGMRES_MAX_ITERATIONS:-200}
fgmres_mg_vcycles=${WOR182_FGMRES_MG_VCYCLES:-1}
diagnostic_verbosity=${WOR182_DIAGNOSTIC_VERBOSITY:-0}
surface_mach_diagnostic_threshold=${WOR182_SURFACE_MACH_DIAGNOSTIC_THRESHOLD:--1.0}
surface_pressure_ratio_diagnostic_threshold=${WOR182_SURFACE_PRESSURE_RATIO_DIAGNOSTIC_THRESHOLD:--1.0}
taper_exchange_diagnostic_time_threshold=${WOR182_TAPER_EXCHANGE_DIAGNOSTIC_TIME_THRESHOLD:--1.0}
nr_backtrack_max=${WOR182_NR_BACKTRACK_MAX:-4}
nr_min_step_scale=${WOR182_NR_MIN_STEP_SCALE:-0.05}
mixed_frame_terms=${WOR182_MIXED_FRAME_TERMS:-true}
mixed_frame_transport=${WOR182_MIXED_FRAME_TRANSPORT:-true}
jacobian_check=${WOR182_JACOBIAN_CHECK:-false}
jacobian_check_epsilon=${WOR182_JACOBIAN_CHECK_EPSILON:-1.0e-4}
surface_refinement_level=${WOR182_SURFACE_REFINEMENT_LEVEL:-2}
surface_refinement_density=${WOR182_SURFACE_REFINEMENT_DENSITY:-3.0e-9}
surface_refinement_use_tracer=${WOR182_SURFACE_REFINEMENT_USE_TRACER:-false}
rebuild_radiative_surface=${WOR182_REBUILD_RADIATIVE_SURFACE:-false}
radiative_surface_match_density=${WOR182_RADIATIVE_SURFACE_MATCH_DENSITY:-1.0e-9}
radiative_surface_superadiabatic_peak=${WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_PEAK:-0.0}
radiative_surface_superadiabatic_width=${WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_WIDTH:-0.1}
relaxation_velocity_tau=${WOR182_RELAXATION_VELOCITY_TAU:--1.0}
relaxation_taper_start=${WOR182_RELAXATION_TAPER_START:--1.0}
relaxation_taper_end=${WOR182_RELAXATION_TAPER_END:--1.0}
relaxation_core_radius=${WOR182_RELAXATION_CORE_RADIUS:--1.0}
relaxation_core_taper_width=${WOR182_RELAXATION_CORE_TAPER_WIDTH:-0.0}
relaxation_core_strength=${WOR182_RELAXATION_CORE_STRENGTH:-1.0}
relaxation_core_tau=${WOR182_RELAXATION_CORE_TAU:-$relaxation_velocity_tau}
core_luminosity_lsun=${WOR182_CORE_LUMINOSITY_LSUN:-input}
luminosity_arguments=()
if [[ -n ${WOR182_CORE_LUMINOSITY_LSUN+x} ]]; then
  luminosity_arguments+=(problem/core_luminosity_lsun="$core_luminosity_lsun")
fi
core_relaxation_arguments=(
  problem/relaxation_core_radius_cm="$relaxation_core_radius")
# Always forward the radius so a negative disabled sentinel overrides any
# active core-relaxation radius persisted in a restart.  The remaining values
# only matter when the requested radius is positive.
if [[ -n ${WOR182_RELAXATION_CORE_RADIUS+x} ]] \
    && awk -v radius="$relaxation_core_radius" \
      'BEGIN { exit !(radius > 0.0) }'; then
  core_relaxation_arguments+=(
    problem/relaxation_core_taper_width_cm="$relaxation_core_taper_width"
    problem/relaxation_core_strength="$relaxation_core_strength"
    problem/relaxation_core_tau="$relaxation_core_tau")
fi
tasks_per_node=${WOR182_TASKS_PER_NODE:-56}
job_nodes=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
launch_tasks=$((job_nodes * tasks_per_node))
# An exported stale SLURM_NTASKS can override the value implied by the new
# allocation.  That previously launched a three-node continuation with one
# MPI rank.  Derive the launch size from the allocation and record both values
# so a rank-layout error is visible in the run provenance.
slurm_ntasks_environment=${SLURM_NTASKS:-unset}
if [[ "$slurm_ntasks_environment" != unset \
      && "$slurm_ntasks_environment" -ne "$launch_tasks" ]]; then
  echo "warning: SLURM_NTASKS=$slurm_ntasks_environment but allocation requires $launch_tasks ranks; using $launch_tasks" >&2
fi
cfl_tag=${cfl//./p}
time_tag=${target_time//./p}
run=/work/mizutaniks/wor182/${model_tag}_tabulated_eos_cfl${cfl_tag}_t${time_tag}_${SLURM_JOB_ID}

mkdir -p "$run"
cd "$repository"
repository=$(pwd -P)
test -x "$athena_binary"
test -s "$restart"
test -s "$input"
actual_athena_sha256=$(sha256sum "$athena_binary" | awk '{print $1}')
if [[ -n "$expected_athena_sha256" \
      && "$actual_athena_sha256" != "$expected_athena_sha256" ]]; then
  echo "Athena binary digest mismatch: expected $expected_athena_sha256, got $actual_athena_sha256" >&2
  exit 2
fi
case ${SLURM_JOB_PARTITION:-} in
  M-bulk*|M-large*|P-bulk*|P-large*)
    if [[ -z "$preflight_job" ]]; then
      echo "long-queue launch requires WOR182_PREFLIGHT_JOB" >&2
      exit 2
    fi
    ;;
esac
if [[ -n "$preflight_job" ]]; then
  preflight_state=$(sacct -X -j "$preflight_job" -n -o State \
    | awk 'NF {print $1; exit}')
  if [[ "$preflight_state" != COMPLETED ]]; then
    echo "preflight job $preflight_job is '$preflight_state', not COMPLETED" >&2
    exit 2
  fi
fi
git rev-parse HEAD > "$run/git_commit.txt"
git status --short > "$run/git_status.txt"
env | LC_ALL=C sort | grep -E '^ATHENA_(NRFLD|FLD|WOR182)_' \
  > "$run/operator_environment.txt" || true
sha256sum "$athena_binary" "$restart" "$input" \
  data/eos/rsg_tomida2013_material_eos.tab \
  data/opacity/rsg_gray_opacity_t7.h5 > "$run/provenance.sha256"
printf 'repository=%s\nathena_binary=%s\nathena_sha256=%s\nrestart=%s\ninput=%s\npreflight_job=%s\nrestart_input_overlay=%s\nrestart_independent_io=%s\nmodel_tag=%s\ntarget_time=%s\ncfl=%s\nnlim=%s\nintegrator=%s\nxorder=%s\nrestart_dcycle=%s\nhistory_dcycle=%s\nslice_output_dt=%s\nfgmres_threshold=%s\nfgmres_restart=%s\nfgmres_max_iterations=%s\nfgmres_mg_vcycles=%s\ndiagnostic_verbosity=%s\nsurface_mach_diagnostic_threshold=%s\nsurface_pressure_ratio_diagnostic_threshold=%s\ntaper_exchange_diagnostic_time_threshold=%s\nnr_backtrack_max=%s\nnr_min_step_scale=%s\nmixed_frame_terms=%s\nmixed_frame_transport=%s\njacobian_check=%s\njacobian_check_epsilon=%s\nsurface_refinement_level=%s\nsurface_refinement_density=%s\nsurface_refinement_use_tracer=%s\nrebuild_radiative_surface=%s\nradiative_surface_match_density_g_cm3=%s\nradiative_surface_superadiabatic_peak=%s\nradiative_surface_superadiabatic_width_fraction=%s\nrelaxation_velocity_tau=%s\nrelaxation_taper_start=%s\nrelaxation_taper_end=%s\nrelaxation_core_radius_cm=%s\nrelaxation_core_taper_width_cm=%s\nrelaxation_core_strength=%s\nrelaxation_core_tau=%s\ncore_luminosity_lsun=%s\ntasks_per_node=%s\njob_nodes=%s\nlaunch_tasks=%s\nslurm_ntasks_environment=%s\n' \
  "$repository" "$athena_binary" "$actual_athena_sha256" \
  "$restart" "$input" "$preflight_job" \
  "$restart_input_overlay" "$restart_independent_io" "$model_tag" \
  "$target_time" "$cfl" "$nlim" "$integrator" "$xorder" \
  "$restart_dcycle" "$history_dcycle" "$slice_output_dt" "$fgmres_threshold" \
  "$fgmres_restart" "$fgmres_max_iterations" "$fgmres_mg_vcycles" \
  "$diagnostic_verbosity" "$surface_mach_diagnostic_threshold" \
  "$surface_pressure_ratio_diagnostic_threshold" \
  "$taper_exchange_diagnostic_time_threshold" \
  "$nr_backtrack_max" "$nr_min_step_scale" \
  "$mixed_frame_terms" "$mixed_frame_transport" \
  "$jacobian_check" "$jacobian_check_epsilon" \
  "$surface_refinement_level" "$surface_refinement_density" \
  "$surface_refinement_use_tracer" \
  "$rebuild_radiative_surface" "$radiative_surface_match_density" \
  "$radiative_surface_superadiabatic_peak" \
  "$radiative_surface_superadiabatic_width" \
  "$relaxation_velocity_tau" "$relaxation_taper_start" \
  "$relaxation_taper_end" "$relaxation_core_radius" \
  "$relaxation_core_taper_width" "$relaxation_core_strength" \
  "$relaxation_core_tau" \
  "$core_luminosity_lsun" \
  "$tasks_per_node" "$job_nodes" "$launch_tasks" \
  "$slurm_ntasks_environment" \
  > "$run/run_config.txt"
printf 'explicit_positivity_diagnostics=%s\n' \
  "${WOR182_EXPLICIT_POSITIVITY_DIAGNOSTICS:-input}" >> "$run/run_config.txt"

set +e
restart_arguments=(-r "$restart")
if [[ "$restart_input_overlay" == true ]]; then
  restart_arguments+=(-i "$input")
elif [[ "$restart_input_overlay" == false ]]; then
  # Add only the newly introduced diagnostic key. A full fresh-start input
  # would overwrite mesh/model settings saved in the checkpoint.
  printf '<fld>\nmixed_frame_ledger_limit = %s\n' \
    "${WOR182_MIXED_LEDGER_LIMIT:-0}" > "$run/diagnostic_overlay.in"
  restart_arguments+=(-i "$run/diagnostic_overlay.in")
  sha256sum "$run/diagnostic_overlay.in" >> "$run/provenance.sha256"
else
  echo 'WOR182_RESTART_INPUT_OVERLAY must be true or false' >&2
  exit 2
fi
export ATHENA_RESTART_INDEPENDENT_IO="$restart_independent_io"
/usr/bin/time -f 'wall_s=%e maxrss_kb=%M' -o "$run/time.log" \
  srun --nodes="$job_nodes" -n"$launch_tasks" \
  --ntasks-per-node="$tasks_per_node" \
  "$athena_binary" "${restart_arguments[@]}" -d "$run" \
  time/integrator="$integrator" time/xorder="$xorder" \
  fld/mixed_frame_ledger_limit="${WOR182_MIXED_LEDGER_LIMIT:-0}" \
  time/cfl_number="$cfl" time/nlim="$nlim" time/tlim="$target_time" \
  time/ncycle_out=1 \
  fld/include_mixed_frame_terms="$mixed_frame_terms" \
  fld/mixed_frame_transport="$mixed_frame_transport" \
  "${positivity_arguments[@]}" \
  nrfld/linear_solver=fgmres nrfld/fgmres_threshold="$fgmres_threshold" \
  nrfld/fgmres_restart="$fgmres_restart" \
  nrfld/fgmres_max_iterations="$fgmres_max_iterations" \
  nrfld/fgmres_mg_vcycles="$fgmres_mg_vcycles" \
  nrfld/diagnostic_verbosity="$diagnostic_verbosity" \
  nrfld/nr_backtrack_max="$nr_backtrack_max" \
  nrfld/nr_min_step_scale="$nr_min_step_scale" \
  nrfld/jacobian_check="$jacobian_check" \
  nrfld/jacobian_check_epsilon="$jacobian_check_epsilon" \
  problem/surface_refinement_level="$surface_refinement_level" \
  problem/surface_refinement_density_g_cm3="$surface_refinement_density" \
  problem/surface_refinement_use_tracer="$surface_refinement_use_tracer" \
  problem/rebuild_radiative_surface="$rebuild_radiative_surface" \
  problem/radiative_surface_match_density_g_cm3="$radiative_surface_match_density" \
  problem/radiative_surface_superadiabatic_peak="$radiative_surface_superadiabatic_peak" \
  problem/radiative_surface_superadiabatic_width_fraction="$radiative_surface_superadiabatic_width" \
  problem/surface_mach_diagnostic_threshold="$surface_mach_diagnostic_threshold" \
  problem/surface_pressure_ratio_diagnostic_threshold="$surface_pressure_ratio_diagnostic_threshold" \
  problem/taper_exchange_diagnostic_time_threshold_s="$taper_exchange_diagnostic_time_threshold" \
  problem/relaxation_velocity_tau="$relaxation_velocity_tau" \
  problem/relaxation_taper_start="$relaxation_taper_start" \
  problem/relaxation_taper_end="$relaxation_taper_end" \
  "${luminosity_arguments[@]}" \
  "${core_relaxation_arguments[@]}" \
  output1/dcycle="$history_dcycle" output2/dcycle="$restart_dcycle" \
  output3/dt="$slice_output_dt" output4/dt="$slice_output_dt" \
  > "$run/stdout.log" 2> "$run/stderr.log"
status=$?
set -e

# Some MPI launchers return success when every rank exits through Athena's
# command-line parameter fatal path.  Do not allow that to masquerade as a
# completed numerical gate.
if grep -Eq 'FATAL ERROR|^scf_rsg:' "$run/stdout.log" "$run/stderr.log"; then
  status=1
fi

grep -E '^cycle=|\[NR\] status=|\[LINEAR_FGMRES\]|\[SCF_(SURFACE_MACH|SURFACE_PRESSURE|TAPER_EXCHANGE)_CELL\]|FATAL ERROR' \
  "$run/stdout.log" "$run/stderr.log" > "$run/summary.log" || true
sacct -j "${SLURM_JOB_ID}" -n -P \
  --format=JobID,State,Elapsed,TotalCPU,MaxRSS,MaxVMSize,AllocCPUS \
  > "$run/slurm_accounting.txt" || true
cat "$run/time.log"
tail -n 100 "$run/summary.log"
exit "$status"
