#!/bin/bash
# Submit on XD; each long run requires its own successful short preflight.
set -euo pipefail
variant=${1:?matched_box, surface_l2, half_heating, or tapered_relaxation}
phase=${2:-smoke}
export WOR182_REPOSITORY=/home/mizutaniks/simulation/athena-wor182-restart-independent-io
export WOR182_ATHENA_SHA256=6615c99853f5fb45c22dc87f795ecd47a54150d50daf435f97c4dec2a9a983b0
export WOR182_INPUT=inputs/rsg/athinput.mesa_scf_rsg_corecut7p00_q025_corot_fld4wz_l3_tabulated
export WOR182_PROFILE_FILE=/work/mizutaniks/wor182/source_profiles/coarse_core_m8p0066_r129_521b658/nonrot_nr16384_tapered.csv
export WOR182_PROFILE_SHA256=7cc6a7ebfbb474eea5fe347179ea5f4c6e4f26f681675886414e9e8df2dbaafc
export WOR182_ANGULAR_VELOCITY=0 WOR182_ROTATE_ATMOSPHERE=false
export WOR182_ATMOSPHERE_REFERENCE_RADIUS=7.8213363850990188e13 WOR182_SURFACE_POLAR_RADIUS=7.8213363850990188e13
export WOR182_SURFACE_MATCH_RADIUS=5.6416446231684680e13 WOR182_SURFACE_MATCH_POLAR_RADIUS=5.6416446231684680e13
export WOR182_PLANCK_TAPER_RADIUS=5.6416446231684680e13 WOR182_PLANCK_TAPER_POLAR_RADIUS=5.6416446231684680e13
export WOR182_GAS_MASS=2.8707161773208171e34 WOR182_CORE_MASS=1.3051292870936540e34
export WOR182_CORE_SUPPORT_RADIUS=8.9658989327023711e12 WOR182_LUMINOSITY_HEATING_RADIUS_CM=8.9658989327023711e12
export WOR182_MESH_ROOT_NX=32 WOR182_MESH_HALF_WIDTH_RSUN=1200
export WOR182_SURFACE_REFINEMENT_LEVEL=1 WOR182_SURFACE_REFINEMENT_USE_TRACER=true
export WOR182_CORE_LUMINOSITY_LSUN=1.1631598e5
export WOR182_CFL=0.3 WOR182_FGMRES_RESTART=40 WOR182_FGMRES_MAX_ITERATIONS=400
export WOR182_RADIATION_STARTUP_DT_CAP=-1 WOR182_RADIATION_STARTUP_DT_END=0
export WOR182_RESTART_DCYCLE=200 WOR182_NLIM=-1 WOR182_TLIM=4700.6031
case "$variant" in
  matched_box) export WOR182_MESH_HALF_WIDTH_RSUN=1800 ;;
  surface_l2) export WOR182_SURFACE_REFINEMENT_LEVEL=2 ;;
  surface_l3)
    export WOR182_SURFACE_REFINEMENT_LEVEL=3
    # First refinement comparison spans three dynamical times; extend only
    # after measured cost and transport diagnostics are available.
    export WOR182_TLIM=1410.18093 ;;
  thin_atmosphere)
    export WOR182_ATMOSPHERE_DENSITY=1.7e-12
    export WOR182_ATMOSPHERE_PRESSURE=2.224714707
    ;;
  outer_coupling|radiative_surface|superad_02|superad_05|superad_00_aligned|superad_02_aligned|superad_05_aligned)
    # Retain gas/radiation exchange through the extended stellar taper.
    # This changes the physical surface treatment and is a separate control.
    export WOR182_PLANCK_TAPER_RADIUS=7.8213363850990188e13
    export WOR182_PLANCK_TAPER_POLAR_RADIUS=7.8213363850990188e13
    if [[ "$variant" != outer_coupling ]]; then
      export WOR182_REBUILD_RADIATIVE_SURFACE=true
      export WOR182_RADIATIVE_SURFACE_MATCH_DENSITY=1.0e-9
    fi
    if [[ "$variant" == superad_* ]]; then
      export WOR182_REPOSITORY=/home/mizutaniks/simulation/athena-wor182-thermal-budget
      export WOR182_ATHENA_SHA256=52bf95578b592e596b635e102e2ea7e292b2f9b544cc44e5be9963283cba039d
      export WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_PEAK=0.2
      [[ "$variant" != superad_05* ]] || export WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_PEAK=0.5
      # Reconstructed profiles have smaller radii. End the 3e12 cm exchange
      # taper at that measured edge, rather than coupling hot artificial gas.
      if [[ "$variant" == superad_00_aligned ]]; then
        export WOR182_RADIATIVE_SURFACE_SUPERADIABATIC_PEAK=0.0
        export WOR182_PLANCK_TAPER_RADIUS=7.60803731e13
        export WOR182_PLANCK_TAPER_POLAR_RADIUS=7.60803731e13
      elif [[ "$variant" == superad_02_aligned ]]; then
        export WOR182_PLANCK_TAPER_RADIUS=7.29089444e13
        export WOR182_PLANCK_TAPER_POLAR_RADIUS=7.29089444e13
      elif [[ "$variant" == superad_05_aligned ]]; then
        export WOR182_PLANCK_TAPER_RADIUS=7.10076083e13
        export WOR182_PLANCK_TAPER_POLAR_RADIUS=7.10076083e13
      fi
    fi
    ;;
  half_heating) export WOR182_CORE_LUMINOSITY_LSUN=5.815799e4 ;;
  tapered_relaxation)
    # Linear taper of drag coefficient, not Ohlmann's exponential tau law.
    # Damping vanishes at 5 t_dyn; target includes 5 undamped t_dyn.
    export WOR182_RELAXATION_VELOCITY_TAU=47.006031
    export WOR182_RELAXATION_TAPER_START=940.12062
    export WOR182_RELAXATION_TAPER_END=2350.30155
    ;;
  *) exit 2 ;;
esac
export WOR182_MODEL_TAG=m8_nor_${variant}_${phase}_20261206
case "$phase" in
  smoke)
    export WOR182_NLIM=10
    options=(--partition="${WOR182_SMOKE_PARTITION:-M-debug}" --nodes=1 --ntasks=56 --time=00:15:00)
    ;;
  long)
    preflight=${3:?successful preflight job ID required}
    state=$(sacct -X -n -j "$preflight" -o State | xargs)
    [[ "$state" == COMPLETED ]] || { echo "Preflight state: $state" >&2; exit 2; }
    export WOR182_PREFLIGHT_JOB_ID="$preflight"
    options=(--partition=M-bulk-a --nodes=2 --ntasks=112 --time=04:00:00)
    if [[ "$variant" == surface_l3 ]]; then
      options=(--partition=M-bulk-a --nodes=3 --ntasks=168 --time=12:00:00)
    fi
    ;;
  *) exit 2 ;;
esac
sbatch --parsable "${options[@]}" --job-name="w182_${variant}_${phase}" \
  "$WOR182_REPOSITORY/analysis/wor182/xd_q025_corot_tabulated_eos_gate.sh"
