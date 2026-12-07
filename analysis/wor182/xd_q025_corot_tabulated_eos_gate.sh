#!/bin/bash
#SBATCH --partition=M-test-a
#SBATCH --nodes=3
#SBATCH --ntasks=168
#SBATCH --ntasks-per-node=56
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor182_tab_eos
#SBATCH --output=/work/mizutaniks/wor182/tabulated_eos_%j.out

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

repository=${WOR182_REPOSITORY:-$HOME/simulation/athena-wor182-tabulated-eos}
expected_athena_sha256=${WOR182_ATHENA_SHA256:-}
input=${WOR182_INPUT:-inputs/rsg/athinput.mesa_scf_rsg_corecut7p00_q025_corot_fld4wz_l4_tabulated}
model_tag=${WOR182_MODEL_TAG:-q025_corot}
profile_file=${WOR182_PROFILE_FILE:-data/ic/rsg21_mesa_scf_corecut7p00_q025_corot_nr16384_taper_rho3e-9_gamma5_3_atm1p7e-11_t1e4.csv}
expected_profile_sha256=${WOR182_PROFILE_SHA256:-}
angular_velocity=${WOR182_ANGULAR_VELOCITY:-4.0100850320255668e-8}
atmosphere_density=${WOR182_ATMOSPHERE_DENSITY:-1.7e-11}
atmosphere_pressure=${WOR182_ATMOSPHERE_PRESSURE:-2.224714707e1}
atmosphere_reference_radius=${WOR182_ATMOSPHERE_REFERENCE_RADIUS:-7.0479108661544016e13}
surface_polar_radius=${WOR182_SURFACE_POLAR_RADIUS:-6.3573075498874664e13}
surface_match_radius=${WOR182_SURFACE_MATCH_RADIUS:-6.4517279030778633e13}
surface_match_polar_radius=${WOR182_SURFACE_MATCH_POLAR_RADIUS:-5.9356292186235469e13}
rotate_atmosphere=${WOR182_ROTATE_ATMOSPHERE:-true}
gas_mass=${WOR182_GAS_MASS:-2.8801452052462170e34}
core_mass=${WOR182_CORE_MASS:-1.2962446564904497e34}
core_support_radius=${WOR182_CORE_SUPPORT_RADIUS:-4.5207406562668779e12}
planck_taper_radius=${WOR182_PLANCK_TAPER_RADIUS:-6.4517279030778633e13}
planck_taper_polar_radius=${WOR182_PLANCK_TAPER_POLAR_RADIUS:-5.9356292186235469e13}
nlim=${WOR182_NLIM:-0}
tlim=${WOR182_TLIM:-1.0e-3}
integrator=${WOR182_INTEGRATOR:-rk4}
cfl=${WOR182_CFL:-0.1}
restart_dcycle=${WOR182_RESTART_DCYCLE:-1000}
core_luminosity_lsun=${WOR182_CORE_LUMINOSITY_LSUN:-1.1631598e5}
luminosity_heating_radius_cm=${WOR182_LUMINOSITY_HEATING_RADIUS_CM:-4.5207406562668779e12}
rebuild_radiative_surface=${WOR182_REBUILD_RADIATIVE_SURFACE:-false}
radiative_surface_match_density=${WOR182_RADIATIVE_SURFACE_MATCH_DENSITY:-1.0e-9}
radiative_surface_superadiabatic_peak=${WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_PEAK:-0.0}
radiative_surface_superadiabatic_width=${WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_WIDTH:-0.1}
pointwise_fld_surface_cells=${WOR182_POINTWISE_FLD_SURFACE_CELLS:-false}
radiation_startup_dt_cap=${WOR182_RADIATION_STARTUP_DT_CAP:-input}
radiation_startup_dt_end=${WOR182_RADIATION_STARTUP_DT_END:-input}
radiation_startup_arguments=()
if [[ -n ${WOR182_RADIATION_STARTUP_DT_CAP+x} ]]; then
  radiation_startup_arguments+=(
    problem/radiation_startup_dt_cap="$radiation_startup_dt_cap")
fi
if [[ -n ${WOR182_RADIATION_STARTUP_DT_END+x} ]]; then
  radiation_startup_arguments+=(
    problem/radiation_startup_dt_end="$radiation_startup_dt_end")
fi
fgmres_threshold=${WOR182_FGMRES_THRESHOLD:-1.0e-4}
fgmres_restart=${WOR182_FGMRES_RESTART:-20}
fgmres_max_iterations=${WOR182_FGMRES_MAX_ITERATIONS:-200}
fgmres_mg_vcycles=${WOR182_FGMRES_MG_VCYCLES:-1}
surface_refinement_level=${WOR182_SURFACE_REFINEMENT_LEVEL:-2}
surface_refinement_density=${WOR182_SURFACE_REFINEMENT_DENSITY:-3.0e-9}
surface_refinement_use_tracer=${WOR182_SURFACE_REFINEMENT_USE_TRACER:-false}
mesh_root_nx=${WOR182_MESH_ROOT_NX:-input}
mesh_half_width_rsun=${WOR182_MESH_HALF_WIDTH_RSUN:-input}
mesh_arguments=()
if [[ -n ${WOR182_MESH_ROOT_NX+x} ]]; then
  mesh_arguments+=(mesh/nx1="$mesh_root_nx" mesh/nx2="$mesh_root_nx"
    mesh/nx3="$mesh_root_nx")
fi
if [[ -n ${WOR182_MESH_HALF_WIDTH_RSUN+x} ]]; then
  mesh_arguments+=(mesh/x1min="-$mesh_half_width_rsun"
    mesh/x1max="$mesh_half_width_rsun"
    mesh/x2min="-$mesh_half_width_rsun"
    mesh/x2max="$mesh_half_width_rsun"
    mesh/x3min="-$mesh_half_width_rsun"
    mesh/x3max="$mesh_half_width_rsun")
fi
surface_mach_diagnostic_threshold=${WOR182_SURFACE_MACH_DIAGNOSTIC_THRESHOLD:--1.0}
relaxation_velocity_tau=${WOR182_RELAXATION_VELOCITY_TAU:--1.0}
relaxation_taper_start=${WOR182_RELAXATION_TAPER_START:--1.0}
relaxation_taper_end=${WOR182_RELAXATION_TAPER_END:--1.0}
relaxation_core_radius=${WOR182_RELAXATION_CORE_RADIUS:--1.0}
relaxation_core_taper_width=${WOR182_RELAXATION_CORE_TAPER_WIDTH:-0.0}
relaxation_core_strength=${WOR182_RELAXATION_CORE_STRENGTH:-1.0}
relaxation_core_tau=${WOR182_RELAXATION_CORE_TAU:-$relaxation_velocity_tau}
core_relaxation_arguments=()
if [[ -n ${WOR182_RELAXATION_CORE_RADIUS+x} ]]; then
  core_relaxation_arguments=(
    problem/relaxation_core_radius_cm="$relaxation_core_radius"
    problem/relaxation_core_taper_width_cm="$relaxation_core_taper_width"
    problem/relaxation_core_strength="$relaxation_core_strength"
    problem/relaxation_core_tau="$relaxation_core_tau")
fi
tasks_per_node=${WOR182_TASKS_PER_NODE:-56}
run=/work/mizutaniks/wor182/${model_tag}_tabulated_eos_${SLURM_JOB_ID}

mkdir -p "$run"
cd "$repository"
repository=$(pwd -P)
test -x bin/athena
test -s "$input"
test -s "$profile_file"
actual_athena_sha256=$(sha256sum bin/athena | awk '{print $1}')
if [[ -n "$expected_athena_sha256" \
      && "$actual_athena_sha256" != "$expected_athena_sha256" ]]; then
  echo "Athena binary digest mismatch: expected $expected_athena_sha256, got $actual_athena_sha256" >&2
  exit 2
fi
actual_profile_sha256=$(sha256sum "$profile_file" | awk '{print $1}')
if [[ -n "$expected_profile_sha256" ]]; then
  if [[ "$actual_profile_sha256" != "$expected_profile_sha256" ]]; then
    echo "profile digest mismatch: expected $expected_profile_sha256, got $actual_profile_sha256" >&2
    exit 2
  fi
fi
git rev-parse HEAD > "$run/git_commit.txt"
git status --short > "$run/git_status.txt"
env | LC_ALL=C sort | grep -E '^ATHENA_(NRFLD|FLD|WOR182)_' \
  > "$run/operator_environment.txt" || true
sha256sum bin/athena "$input" "$profile_file" \
  data/eos/rsg_tomida2013_material_eos.tab \
  data/opacity/rsg_gray_opacity_t7.h5 > "$run/provenance.sha256"
printf 'repository=%s\nathena_sha256=%s\ninput=%s\nmodel_tag=%s\nprofile_file=%s\nprofile_sha256=%s\nangular_velocity_rad_s=%s\natmosphere_density_g_cm3=%s\natmosphere_pressure_dyn_cm2=%s\natmosphere_reference_radius_cm=%s\nsurface_polar_radius_cm=%s\nsurface_match_radius_cm=%s\nsurface_match_polar_radius_cm=%s\nrotate_atmosphere=%s\ngas_mass_g=%s\ncore_mass_g=%s\ncore_support_radius_cm=%s\nplanck_taper_radius_cm=%s\nplanck_taper_polar_radius_cm=%s\nmesh_root_nx=%s\nmesh_half_width_rsun=%s\nsurface_refinement_level=%s\nsurface_refinement_density_g_cm3=%s\nsurface_refinement_use_tracer=%s\nintegrator=%s\nnlim=%s\ntlim=%s\ncfl=%s\ncore_luminosity_lsun=%s\nluminosity_heating_radius_cm=%s\nrebuild_radiative_surface=%s\nradiative_surface_match_density_g_cm3=%s\nradiative_surface_superadiabatic_peak=%s\nradiative_surface_superadiabatic_width_fraction=%s\npointwise_fld_surface_cells=%s\nsurface_mach_diagnostic_threshold=%s\nrelaxation_velocity_tau=%s\nrelaxation_taper_start=%s\nrelaxation_taper_end=%s\nrelaxation_core_radius_cm=%s\nrelaxation_core_taper_width_cm=%s\nrelaxation_core_strength=%s\nrelaxation_core_tau=%s\ntasks_per_node=%s\n' \
  "$repository" "$actual_athena_sha256" \
  "$input" "$model_tag" "$profile_file" "$actual_profile_sha256" "$angular_velocity" \
  "$atmosphere_density" "$atmosphere_pressure" \
  "$atmosphere_reference_radius" "$surface_polar_radius" \
  "$surface_match_radius" "$surface_match_polar_radius" \
  "$rotate_atmosphere" "$gas_mass" "$core_mass" "$core_support_radius" \
  "$planck_taper_radius" \
  "$planck_taper_polar_radius" \
  "$mesh_root_nx" "$mesh_half_width_rsun" \
  "$surface_refinement_level" "$surface_refinement_density" \
  "$surface_refinement_use_tracer" \
  "$integrator" "$nlim" "$tlim" "$cfl" \
  "$core_luminosity_lsun" "$luminosity_heating_radius_cm" \
  "$rebuild_radiative_surface" \
  "$radiative_surface_match_density" \
  "$radiative_surface_superadiabatic_peak" \
  "$radiative_surface_superadiabatic_width" \
  "$pointwise_fld_surface_cells" \
  "$surface_mach_diagnostic_threshold" "$relaxation_velocity_tau" \
  "$relaxation_taper_start" "$relaxation_taper_end" \
  "$relaxation_core_radius" "$relaxation_core_taper_width" \
  "$relaxation_core_strength" "$relaxation_core_tau" "$tasks_per_node" \
  > "$run/run_config.txt"
printf 'fgmres_threshold=%s\nfgmres_restart=%s\nfgmres_max_iterations=%s\nfgmres_mg_vcycles=%s\n' \
  "$fgmres_threshold" "$fgmres_restart" "$fgmres_max_iterations" \
  "$fgmres_mg_vcycles" >> "$run/run_config.txt"
printf 'restart_dcycle=%s\nradiation_startup_dt_cap=%s\nradiation_startup_dt_end=%s\n' \
  "$restart_dcycle" "$radiation_startup_dt_cap" \
  "$radiation_startup_dt_end" >> "$run/run_config.txt"

printf 'atmosphere_temperature_k=%s\natmosphere_pressure_from_eos=%s\natmosphere_planck_taper_enabled=%s\nluminosity_ramp_start=%s\nluminosity_ramp_duration=%s\n' \
  "${WOR182_ATMOSPHERE_TEMPERATURE:-1.0e4}" \
  "${WOR182_ATMOSPHERE_PRESSURE_FROM_EOS:-false}" \
  "${WOR182_PLANCK_TAPER_ENABLED:-true}" \
  "${WOR182_LUMINOSITY_RAMP_START:-0}" \
  "${WOR182_LUMINOSITY_RAMP_DURATION:-0}" >> "$run/run_config.txt"

printf 'radiation_external_temperature=%s\n' \
  "${WOR182_EXTERNAL_RADIATION_TEMPERATURE:-100}" >> "$run/run_config.txt"

printf 'hydro_pressure_floor_code=%s\n' \
  "${WOR182_PRESSURE_FLOOR:-1.0e-9}" >> "$run/run_config.txt"

set +e
/usr/bin/time -f 'wall_s=%e maxrss_kb=%M' -o "$run/time.log" \
  srun -n"$SLURM_NTASKS" --ntasks-per-node="$tasks_per_node" \
  bin/athena -i "$input" -d "$run" \
  time/integrator="$integrator" time/nlim="$nlim" time/tlim="$tlim" \
  fld/mixed_frame_ledger_limit="${WOR182_MIXED_LEDGER_LIMIT:-0}" \
  time/cfl_number="$cfl" time/ncycle_out=1 \
  "${mesh_arguments[@]}" \
  problem/scf_profile_file="$profile_file" \
  problem/angular_velocity_rad_s="$angular_velocity" \
  hydro/pfloor="${WOR182_PRESSURE_FLOOR:-1.0e-9}" \
  problem/radiation_external_temperature="${WOR182_EXTERNAL_RADIATION_TEMPERATURE:-100}" \
  problem/atmosphere_temperature_k="${WOR182_ATMOSPHERE_TEMPERATURE:-1.0e4}" \
  problem/atmosphere_pressure_from_eos="${WOR182_ATMOSPHERE_PRESSURE_FROM_EOS:-false}" \
  problem/atmosphere_planck_taper_enabled="${WOR182_PLANCK_TAPER_ENABLED:-true}" \
  problem/luminosity_ramp_start="${WOR182_LUMINOSITY_RAMP_START:-0}" \
  problem/luminosity_ramp_duration="${WOR182_LUMINOSITY_RAMP_DURATION:-0}" \
  problem/atmosphere_density_g_cm3="$atmosphere_density" \
  problem/atmosphere_pressure_dyn_cm2="$atmosphere_pressure" \
  problem/atmosphere_reference_radius_cm="$atmosphere_reference_radius" \
  problem/surface_polar_radius_cm="$surface_polar_radius" \
  problem/surface_match_radius_cm="$surface_match_radius" \
  problem/surface_match_polar_radius_cm="$surface_match_polar_radius" \
  problem/rotate_atmosphere="$rotate_atmosphere" \
  problem/gas_mass_g="$gas_mass" \
  problem/core_mass_g="$core_mass" \
  problem/core_support_radius_cm="$core_support_radius" \
  problem/atmosphere_planck_taper_radius_cm="$planck_taper_radius" \
  problem/atmosphere_planck_taper_polar_radius_cm="$planck_taper_polar_radius" \
  problem/surface_refinement_level="$surface_refinement_level" \
  problem/surface_refinement_density_g_cm3="$surface_refinement_density" \
  problem/surface_refinement_use_tracer="$surface_refinement_use_tracer" \
  problem/core_luminosity_lsun="$core_luminosity_lsun" \
  problem/luminosity_heating_radius_cm="$luminosity_heating_radius_cm" \
  problem/rebuild_radiative_surface="$rebuild_radiative_surface" \
  problem/radiative_surface_match_density_g_cm3="$radiative_surface_match_density" \
  problem/radiative_surface_superadiabatic_peak="$radiative_surface_superadiabatic_peak" \
  problem/radiative_surface_superadiabatic_width_fraction="$radiative_surface_superadiabatic_width" \
  problem/pointwise_fld_surface_cells="$pointwise_fld_surface_cells" \
  "${radiation_startup_arguments[@]}" \
  nrfld/fgmres_threshold="$fgmres_threshold" \
  nrfld/fgmres_restart="$fgmres_restart" \
  nrfld/fgmres_max_iterations="$fgmres_max_iterations" \
  nrfld/fgmres_mg_vcycles="$fgmres_mg_vcycles" \
  problem/surface_mach_diagnostic_threshold="$surface_mach_diagnostic_threshold" \
  problem/relaxation_velocity_tau="$relaxation_velocity_tau" \
  problem/relaxation_taper_start="$relaxation_taper_start" \
  problem/relaxation_taper_end="$relaxation_taper_end" \
  "${core_relaxation_arguments[@]}" \
  output1/dcycle=1 output2/dcycle="$restart_dcycle" \
  output3/dt=-1 output4/dt=-1 \
  > "$run/stdout.log" 2> "$run/stderr.log"
status=$?
set -e

if grep -Eq 'FATAL ERROR|^scf_rsg:' "$run/stdout.log" "$run/stderr.log"; then
  status=1
fi

grep -E '^cycle=|NR.*status=|FATAL ERROR|^scf_rsg:|EOS|scf_rsg profile=' \
  "$run/stdout.log" "$run/stderr.log" > "$run/summary.log" || true
sacct -j "${SLURM_JOB_ID}" -n -P \
  --format=JobID,State,Elapsed,TotalCPU,MaxRSS,MaxVMSize,AllocCPUS \
  > "$run/slurm_accounting.txt" || true
cat "$run/time.log"
tail -n 100 "$run/summary.log"
tail -n 3 "$run"/*.hst > "$run/luminosity_history_tail.log" 2>/dev/null || true
exit "$status"
