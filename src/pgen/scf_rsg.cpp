//========================================================================================
//! \file scf_rsg.cpp
//! \brief Conservative Cartesian mapping of an axisymmetric rotating SCF RSG.
//!
//! The input table is sampled in physical cgs coordinates.  Each Athena++ cell stores
//! tensor-Gauss volume averages of rho, rho*v, and total HD energy.  The inertial-frame
//! velocity is v=(-Omega*y, Omega*x, 0).  This is deliberately independent of the
//! existing preCE and NR-FLD problem generators.
//========================================================================================

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#if NRMGFLD_ENABLED
#include "../fld/fld.hpp"
#include "../fld/opacity_table.hpp"
#endif
#include "../globals.hpp"
#include "../gravity/gravity.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../multigrid/multigrid.hpp"
#include "../parameter_input.hpp"
#include "../scalars/scalars.hpp"
#if EOS_TABLE_ENABLED
#include "../utils/interp_table.hpp"
#endif
#include "scf_axisymmetric_profile.hpp"
#include "scf_core_softening.hpp"
#include "scf_fld_diagnostic.hpp"
#include "scf_luminosity.hpp"
#include "scf_relaxation.hpp"

#if MAGNETIC_FIELDS_ENABLED
#error "scf_rsg is a hydrodynamic problem and must be built without -b"
#endif
#if !NON_BAROTROPIC_EOS
#error "scf_rsg requires an energy equation (--eos=adiabatic)"
#endif
#if GENERAL_EOS && !EOS_TABLE_ENABLED
#error "scf_rsg general-EOS support currently requires --eos=general/eos_table"
#endif
#if NSCALARS < 2
#error "scf_rsg requires --nscalars=2 (stellar and radiative-layer tracers)"
#endif
#if SELF_GRAVITY_ENABLED != 2
#error "scf_rsg requires multigrid self-gravity (--grav=mg)"
#endif

namespace {

scf_map::AxisymmetricProfile profile;
Real rho_unit, pressure_unit, length_unit, velocity_unit;
Real time_unit, mass_unit, gravity_code, four_pi_gravity_code;
Real angular_velocity, angular_velocity_code, gamma_gas;
Real temperature_unit, lte_temperature_min, lte_temperature_max;
Real atmosphere_density, atmosphere_pressure, atmosphere_sound_speed_squared;
Real atmosphere_density_floor, atmosphere_pressure_floor;
Real atmosphere_reference_radius, surface_polar_radius, atmosphere_monopole_gm;
Real surface_match_equatorial_radius, surface_match_polar_radius;
Real surface_mach_diagnostic_threshold;
Real surface_pressure_ratio_diagnostic_threshold;
Real radiative_surface_match_density;
Real radiative_surface_superadiabatic_peak;
Real radiative_surface_superadiabatic_width;
Real relaxation_velocity_tau, relaxation_taper_start, relaxation_taper_end;
Real relaxation_core_radius, relaxation_core_radius_code;
Real relaxation_core_taper_width, relaxation_core_taper_width_code;
Real relaxation_core_strength, relaxation_core_tau;
#if EOS_TABLE_ENABLED
Real eos_dens_pow;
#endif
Real mean_molecular_weight, core_mass, core_support_radius;
Real core_mass_code, core_support_radius_code, core_gm_code;
Real core_luminosity_lsun, core_luminosity_code;
Real luminosity_ramp_start, luminosity_ramp_duration;
bool planck_taper_enabled;
Real luminosity_heating_radius, luminosity_heating_radius_code;
Real luminosity_kernel_normalization_code;
int quadrature_order;
bool rotate_atmosphere, isothermal_atmosphere, surface_refinement_use_tracer;
bool rebuild_radiative_surface;
scf_map::AtmosphereModel atmosphere_model;
int root_logical_level, surface_refinement_level;
Real surface_tracer_lower, surface_tracer_upper, surface_density_code;
#if NRMGFLD_ENABLED
UserOpacityTable* opacity_table = nullptr;
Real external_radiation_energy_code, planck_taper_radius;
Real planck_taper_polar_radius, planck_taper_width;
Real marshak_alpha;
Real radiation_startup_dt_cap, radiation_startup_dt_end;
Real taper_exchange_diagnostic_time_threshold;
bool pointwise_fld_surface_cells;
#endif
constexpr int kWenozHistoryStart = 29;
// WOR-177's compact softened core needs an L8/L9 resolution comparison on the
// root64 mesh.  Keep one history slot for every level from L0 through L9.
constexpr int kTrackedMeshLevels = 10;
constexpr int kWenozLevelHistoryStart = 33;
constexpr int kWenozFallbackMassHistory =
    kWenozLevelHistoryStart+kTrackedMeshLevels;
constexpr int kMeshBlockHistoryStart = kWenozFallbackMassHistory+1;
constexpr int kSurfaceMachHistoryStart =
    kMeshBlockHistoryStart+kTrackedMeshLevels;
constexpr int kSurfaceMachHistoryCount = 8;
constexpr int kBaseHistoryCount =
    kSurfaceMachHistoryStart+kSurfaceMachHistoryCount;
#if NRMGFLD_ENABLED
constexpr int kRadiationHistoryCount = 5;
#else
constexpr int kRadiationHistoryCount = 0;
#endif
#if EOS_TABLE_ENABLED
constexpr int kEosTableHistoryStart =
    kBaseHistoryCount+kRadiationHistoryCount;
constexpr int kEosTableHistoryCount = 4;
#else
constexpr int kEosTableHistoryCount = 0;
#endif
constexpr int kTotalHistoryCount =
    kBaseHistoryCount+kRadiationHistoryCount+kEosTableHistoryCount;
constexpr int kTaperRadiationHistoryStart = kTotalHistoryCount;
#if NRMGFLD_ENABLED
constexpr int kTaperRadiationHistoryCount = 9;
#else
constexpr int kTaperRadiationHistoryCount = 0;
#endif
constexpr int kFinalHistoryCount =
    kTotalHistoryCount+kTaperRadiationHistoryCount;
constexpr int kRelaxationHistoryStart = kFinalHistoryCount;
constexpr int kRelaxationHistoryCount = 4;
constexpr int kAllHistoryCount = kFinalHistoryCount+kRelaxationHistoryCount;
constexpr int kLuminosityHistory = kAllHistoryCount;
constexpr int kCoreForceHistoryStart = kLuminosityHistory+1;
#if NRMGFLD_ENABLED
constexpr int kCoreForceHistoryCount = 2;
#else
constexpr int kCoreForceHistoryCount = 0;
#endif
constexpr int kTransportHistoryStart = kCoreForceHistoryStart+kCoreForceHistoryCount;
#if NRMGFLD_ENABLED
constexpr int kTransportHistoryCount = 10;
#else
constexpr int kTransportHistoryCount = 0;
#endif
constexpr int kHistoryCount = kTransportHistoryStart+kTransportHistoryCount;

int SurfaceRefinementCondition(MeshBlock* block);

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::stringstream error;
    error << "scf_rsg: " << message;
    ATHENA_ERROR(error);
  }
}

#if NRMGFLD_ENABLED && EOS_TABLE_ENABLED
struct MaterialThermodynamics {
  Real pressure;
  Real energy_density;
  Real nabla_ad;
};

MaterialThermodynamics MaterialStateFromRhoT(
    EosTable& table, Real density, Real temperature) {
  const Real invalid = std::numeric_limits<Real>::quiet_NaN();
  if (!(density > 0.0) || !(temperature > 0.0)) {
    return {invalid, invalid, invalid};
  }
  const Real x1 = std::log10(density);
  if (x1 < table.logRhoMin || x1 > table.logRhoMax || table.nVar <= 3) {
    return {invalid, invalid, invalid};
  }
  const Real target = std::log10(temperature);
  Real lower = table.logEgasMin;
  Real upper = table.logEgasMax;
  const Real t_lower = table.table.interpolate(3, lower, x1);
  const Real t_upper = table.table.interpolate(3, upper, x1);
  if (target < t_lower || target > t_upper) {
    return {invalid, invalid, invalid};
  }
  for (int iteration = 0; iteration < 64; ++iteration) {
    const Real middle = 0.5*(lower+upper);
    if (table.table.interpolate(3, middle, x1) < target) lower = middle;
    else upper = middle;
  }
  const Real temperature_coordinate = 0.5*(lower+upper);
  const Real log_energy = temperature_coordinate-eos_dens_pow*x1
      -std::log10(table.EosRatios(3));
  const Real pressure_coordinate = log_energy
      +std::log10(table.EosRatios(0))+eos_dens_pow*x1;
  if (pressure_coordinate < table.logEgasMin
      || pressure_coordinate > table.logEgasMax) {
    return {invalid, invalid, invalid};
  }
  const Real energy = std::pow(10.0, log_energy);
  const Real pressure = energy*std::pow(
      10.0, table.table.interpolate(0, pressure_coordinate, x1));
  Real nabla_ad = invalid;
  if (table.nVar > 6) {
    const Real nabla_coordinate = log_energy
        +std::log10(table.EosRatios(6))+eos_dens_pow*x1;
    if (nabla_coordinate >= table.logEgasMin
        && nabla_coordinate <= table.logEgasMax) {
      nabla_ad = std::pow(
          10.0, table.table.interpolate(6, nabla_coordinate, x1));
    }
  }
  return {pressure, energy, nabla_ad};
}

Real MaterialPressureFromRhoT(EosTable& table, Real density,
                              Real temperature) {
  return MaterialStateFromRhoT(table, density, temperature).pressure;
}

Real DensityFromMaterialPressureTemperature(EosTable& table,
                                            Real pressure, Real temperature) {
  if (!(pressure > 0.0) || !(temperature > 0.0)) {
    return std::numeric_limits<Real>::quiet_NaN();
  }
  constexpr int kSamples = 160;
  Real previous_x = table.logRhoMin;
  Real previous_pressure = MaterialPressureFromRhoT(
      table, std::pow(10.0, previous_x), temperature);
  for (int sample = 1; sample < kSamples; ++sample) {
    const Real x = table.logRhoMin+(table.logRhoMax-table.logRhoMin)
        *sample/(kSamples-1.0);
    const Real trial_pressure = MaterialPressureFromRhoT(
        table, std::pow(10.0, x), temperature);
    if (std::isfinite(previous_pressure) && std::isfinite(trial_pressure)
        && (previous_pressure-pressure)*(trial_pressure-pressure) <= 0.0) {
      Real lower = previous_x;
      Real upper = x;
      for (int iteration = 0; iteration < 56; ++iteration) {
        const Real middle = 0.5*(lower+upper);
        const Real middle_pressure = MaterialPressureFromRhoT(
            table, std::pow(10.0, middle), temperature);
        if (middle_pressure < pressure) lower = middle;
        else upper = middle;
      }
      return std::pow(10.0, 0.5*(lower+upper));
    }
    previous_x = x;
    previous_pressure = trial_pressure;
  }
  return std::numeric_limits<Real>::quiet_NaN();
}

Real LteTemperatureFromTotalPressure(EosTable& table, Real density,
                                     Real total_pressure) {
  auto residual = [&](Real temperature) {
    return MaterialPressureFromRhoT(table, density, temperature)
        +scf_map::kRadiationConstantCgs*std::pow(temperature,4)/3.0
        -total_pressure;
  };
  Real lower = 0.0, upper = 0.0, previous_temperature = 0.0;
  Real previous_residual = std::numeric_limits<Real>::quiet_NaN();
  for (int sample = 0; sample < 160 && upper == 0.0; ++sample) {
    const Real fraction = sample/159.0;
    const Real temperature = lte_temperature_min
        *std::pow(lte_temperature_max/lte_temperature_min, fraction);
    const Real value = residual(temperature);
    if (std::isfinite(previous_residual) && std::isfinite(value)
        && previous_residual <= 0.0 && value >= 0.0) {
      lower = previous_temperature;
      upper = temperature;
    }
    previous_temperature = temperature;
    previous_residual = value;
  }
  Require(lower > 0.0 && upper > lower,
          "radiative-surface LTE anchor is not bracketed by the EOS table");
  for (int iteration = 0; iteration < 64; ++iteration) {
    const Real middle = std::sqrt(lower*upper);
    if (residual(middle) < 0.0) lower = middle;
    else upper = middle;
  }
  return std::sqrt(lower*upper);
}

Real FluxLimiterGradientRatio(Real flux_over_cerad) {
  if (!(flux_over_cerad >= 0.0) || flux_over_cerad >= 1.0) {
    return std::numeric_limits<Real>::infinity();
  }
  Real lower = 0.0;
  Real upper = 1.0;
  while (RadFLD::FluxLimiterTimesR(upper, false) < flux_over_cerad
         && upper < 1.0e16) upper *= 2.0;
  for (int iteration = 0; iteration < 64; ++iteration) {
    const Real middle = 0.5*(lower+upper);
    if (RadFLD::FluxLimiterTimesR(middle, false) < flux_over_cerad) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return 0.5*(lower+upper);
}

struct RadiativeSurfaceDerivative {
  Real gas_pressure_gradient;
  Real radiation_energy_gradient;
  Real density;
  Real temperature;
  Real opacity;
  Real radiation_flux_fraction;
  Real nabla_ad;
  Real nabla;
  bool radiatively_stable;
};

RadiativeSurfaceDerivative SurfaceDerivative(
    EosTable& table, Real radius, Real potential_gradient,
    Real target_radius, Real luminosity, Real gas_pressure,
    Real radiation_energy) {
  RadiativeSurfaceDerivative result{};
  result.temperature = std::pow(
      radiation_energy/scf_map::kRadiationConstantCgs, 0.25);
  result.density = DensityFromMaterialPressureTemperature(
      table, gas_pressure, result.temperature);
  if (!(result.density > 0.0) || !std::isfinite(result.density)) {
    result.gas_pressure_gradient = result.radiation_energy_gradient =
        std::numeric_limits<Real>::quiet_NaN();
    return result;
  }
  result.opacity = opacity_table->GetOpacityFromRhoT(
      RadFLD::SIGMA_R, result.density, result.temperature);
  const MaterialThermodynamics material = MaterialStateFromRhoT(
      table, result.density, result.temperature);
  result.nabla_ad = material.nabla_ad;
  const Real surface_depth = (target_radius-radius)
      /(radiative_surface_superadiabatic_width*target_radius);
  const Real gradient_cap = result.nabla_ad
      +radiative_surface_superadiabatic_peak
          *std::exp(-surface_depth*surface_depth);
  const Real flux = luminosity/(4.0*PI*radius*radius);
  constexpr Real kLightSpeedCgs = 2.99792458e10;
  // First ask whether FLD carrying the full luminosity would be Schwarzschild
  // stable.  The SCF match point is still in the high-opacity convective
  // envelope, so imposing the full flux there produces an unphysically thin
  // (< R_sun) surface.  In unstable cells cap the thermal gradient at the
  // table-consistent nabla_ad and let unresolved convection carry the
  // remainder.  Use the same flux limiter as the evolution: the diffusion
  // approximation badly underestimates the radiative acceleration in the
  // optically thinner outer tail.
  const Real full_flux_pressure_gradient = result.density
      *(result.opacity*flux/kLightSpeedCgs-potential_gradient);
  const Real full_flux_dlnp = full_flux_pressure_gradient/gas_pressure;
  const Real full_flux_ratio = flux/(kLightSpeedCgs*radiation_energy);
  const Real full_flux_gradient_ratio =
      FluxLimiterGradientRatio(full_flux_ratio);
  const Real full_flux_dlnt = -0.25*result.opacity*result.density
      *full_flux_gradient_ratio;
  const Real nabla_radiative = full_flux_dlnp < 0.0
      ? full_flux_dlnt/full_flux_dlnp
      : std::numeric_limits<Real>::infinity();
  result.radiatively_stable = std::isfinite(nabla_radiative)
      && std::isfinite(result.nabla_ad) && result.nabla_ad > 0.0
      && nabla_radiative <= gradient_cap;
  Real radiation_flux = flux;
  if (result.radiatively_stable) {
    result.nabla = nabla_radiative;
    result.gas_pressure_gradient = full_flux_pressure_gradient;
    result.radiation_energy_gradient = -result.opacity*result.density
        *full_flux_gradient_ratio*radiation_energy;
  } else {
    // On an adiabat, dEr/dr=4 Er nabla_ad dlnP/dr.  Solve this together with
    // F/(c Er)=lambda(R)R and gas HSE, rather than assuming lambda=1/3.
    // The dimensionless flux is bounded both by free streaming and by the
    // value at which radiative acceleration cancels gravity.
    const Real eddington_flux_ratio = potential_gradient
        /(result.opacity*radiation_energy);
    Real lower_flux_ratio = 0.0;
    Real upper_flux_ratio = std::max(
        0.0, std::min(static_cast<Real>(1.0), eddington_flux_ratio));
    for (int iteration = 0; iteration < 64; ++iteration) {
      const Real middle_flux_ratio =
          0.5*(lower_flux_ratio+upper_flux_ratio);
      const Real effective_gravity = std::max(
          static_cast<Real>(0.0), potential_gradient
          -result.opacity*radiation_energy*middle_flux_ratio);
      const Real gradient_ratio = 4.0*gradient_cap*effective_gravity
          /(result.opacity*gas_pressure);
      const Real transported_flux_ratio =
          RadFLD::FluxLimiterTimesR(gradient_ratio, false);
      if (middle_flux_ratio < transported_flux_ratio) {
        lower_flux_ratio = middle_flux_ratio;
      } else {
        upper_flux_ratio = middle_flux_ratio;
      }
    }
    const Real natural_flux = kLightSpeedCgs*radiation_energy
        *0.5*(lower_flux_ratio+upper_flux_ratio);
    radiation_flux = std::max(0.0, std::min(flux, natural_flux));
    result.nabla = gradient_cap;
    result.gas_pressure_gradient = result.density
        *(result.opacity*radiation_flux/kLightSpeedCgs-potential_gradient);
    result.radiation_energy_gradient = 4.0*radiation_energy*result.nabla
        *result.gas_pressure_gradient/gas_pressure;
  }
  result.radiation_flux_fraction = flux > 0.0 ? radiation_flux/flux : 0.0;
  return result;
}

void RebuildRadiativeSurfaceProfile(EosTable& table, Real luminosity) {
  Require(luminosity > 0.0,
          "radiative surface rebuild requires a positive core luminosity");
  int rebuilt_rays = 0;
  long long convective_substeps = 0;
  long long radiative_substeps = 0;
  int maximum_substeps_per_interval = 0;
  Real minimum_end_radius = std::numeric_limits<Real>::infinity();
  Real maximum_end_radius = 0.0;
  Real minimum_layer_thickness = std::numeric_limits<Real>::infinity();
  Real maximum_layer_thickness = 0.0;
  Real minimum_anchor_temperature = std::numeric_limits<Real>::infinity();
  Real maximum_anchor_temperature = 0.0;
  Real minimum_end_temperature = std::numeric_limits<Real>::infinity();
  Real maximum_end_temperature = 0.0;
  Real minimum_anchor_radiation_flux_fraction =
      std::numeric_limits<Real>::infinity();
  Real maximum_anchor_radiation_flux_fraction = 0.0;
  Require(table.nVar > 6,
          "radiative surface rebuild requires tabulated nabla_ad field 6");
  for (std::size_t angular = 0; angular < profile.angular_points(); ++angular) {
    const Real mu = profile.mu(angular);
    // Center the unresolved superadiabatic layer on the physical outer
    // surface, not on the rho=surface_density inner diagnostic isosurface.
    const Real target_radius = 1.0/std::sqrt(
        (1.0-mu*mu)/SQR(atmosphere_reference_radius)
        +mu*mu/SQR(surface_polar_radius));
    std::size_t anchor = profile.radial_points();
    for (std::size_t radial = 1; radial < profile.radial_points(); ++radial) {
      const Real lower = profile.state(radial-1,angular).density;
      const Real upper = profile.state(radial,angular).density;
      if (lower > radiative_surface_match_density
          && upper <= radiative_surface_match_density && upper > 0.0) {
        anchor = radial;
        break;
      }
    }
    Require(anchor < profile.radial_points(),
            "radiative surface match density is not bracketed on every ray");
    scf_map::State& anchor_state = profile.mutable_state(anchor,angular);
    const Real anchor_temperature = LteTemperatureFromTotalPressure(
        table, anchor_state.density, anchor_state.pressure);
    Real radiation_energy = scf_map::kRadiationConstantCgs
        *std::pow(anchor_temperature,4);
    Real gas_pressure = anchor_state.pressure-radiation_energy/3.0;
    Require(gas_pressure > atmosphere_pressure,
            "radiative surface anchor gas pressure is below the atmosphere");
    anchor_state.temperature = anchor_temperature;
    const Real anchor_radius = profile.radius(anchor);
    const Real anchor_potential_gradient = (
        profile.state(anchor+1,angular).gas_potential
        +profile.state(anchor+1,angular).core_potential
        +profile.state(anchor+1,angular).rotational_potential
        -anchor_state.gas_potential-anchor_state.core_potential
        -anchor_state.rotational_potential)
        /(profile.radius(anchor+1)-anchor_radius);
    const RadiativeSurfaceDerivative anchor_derivative = SurfaceDerivative(
        table, anchor_radius, anchor_potential_gradient, target_radius, luminosity,
        gas_pressure, radiation_energy);
    Require(std::isfinite(anchor_derivative.radiation_flux_fraction),
            "radiative surface anchor derivative is invalid");
    minimum_anchor_temperature = std::min(
        minimum_anchor_temperature, anchor_temperature);
    maximum_anchor_temperature = std::max(
        maximum_anchor_temperature, anchor_temperature);
    minimum_anchor_radiation_flux_fraction = std::min(
        minimum_anchor_radiation_flux_fraction,
        anchor_derivative.radiation_flux_fraction);
    maximum_anchor_radiation_flux_fraction = std::max(
        maximum_anchor_radiation_flux_fraction,
        anchor_derivative.radiation_flux_fraction);
    Real last_valid_temperature = anchor_temperature;
    bool ended = false;
    for (std::size_t radial = anchor+1;
         radial < profile.radial_points(); ++radial) {
      scf_map::State& state = profile.mutable_state(radial,angular);
      if (ended) {
        state.density = 0.0;
        state.pressure = 0.0;
        state.enthalpy = 0.0;
        state.temperature = 0.0;
        state.radiative_fraction = 0.0;
        continue;
      }
      const scf_map::State& previous_state = profile.state(radial-1,angular);
      const Real lower_radius = profile.radius(radial-1);
      const Real upper_radius = profile.radius(radial);
      const Real interval = upper_radius-lower_radius;
      const Real lower_potential = previous_state.gas_potential
          +previous_state.core_potential+previous_state.rotational_potential;
      const Real upper_potential = state.gas_potential
          +state.core_potential+state.rotational_potential;
      const Real potential_gradient = (upper_potential-lower_potential)/interval;
      Real position = lower_radius;
      int substeps = 0;
      while (position < upper_radius && substeps < 10000) {
        const RadiativeSurfaceDerivative first = SurfaceDerivative(
            table, position, potential_gradient, target_radius, luminosity,
            gas_pressure, radiation_energy);
        if (!std::isfinite(first.gas_pressure_gradient)
            || !std::isfinite(first.radiation_energy_gradient)) break;
        Real step = upper_radius-position;
        if (first.gas_pressure_gradient != 0.0) {
          step = std::min(step, 0.05*gas_pressure
              /std::abs(first.gas_pressure_gradient));
        }
        if (first.radiation_energy_gradient != 0.0) {
          step = std::min(step, 0.05*radiation_energy
              /std::abs(first.radiation_energy_gradient));
        }
        if (!(step > 0.0) || !std::isfinite(step)) break;
        const Real midpoint_pressure = gas_pressure
            +0.5*step*first.gas_pressure_gradient;
        const Real midpoint_radiation = radiation_energy
            +0.5*step*first.radiation_energy_gradient;
        if (!(midpoint_pressure > 0.0) || !(midpoint_radiation > 0.0)) break;
        const RadiativeSurfaceDerivative midpoint = SurfaceDerivative(
            table, position+0.5*step, potential_gradient, target_radius, luminosity,
            midpoint_pressure, midpoint_radiation);
        if (!std::isfinite(midpoint.gas_pressure_gradient)
            || !std::isfinite(midpoint.radiation_energy_gradient)) break;
        gas_pressure += step*midpoint.gas_pressure_gradient;
        radiation_energy += step*midpoint.radiation_energy_gradient;
        position += step;
        if (midpoint.radiatively_stable) ++radiative_substeps;
        else ++convective_substeps;
        ++substeps;
      }
      maximum_substeps_per_interval = std::max(
          maximum_substeps_per_interval, substeps);
      const Real temperature = radiation_energy > 0.0
          ? std::pow(radiation_energy/scf_map::kRadiationConstantCgs,0.25)
          : 0.0;
      const Real density = DensityFromMaterialPressureTemperature(
          table, gas_pressure, temperature);
      const Real total_pressure = gas_pressure+radiation_energy/3.0;
      const bool valid = position >= upper_radius
          && substeps < 10000 && std::isfinite(density)
          && density > atmosphere_density
          && total_pressure > atmosphere_pressure
          && radiation_energy > 0.0;
      if (!valid) {
        ended = true;
        minimum_end_radius = std::min(minimum_end_radius, upper_radius);
        maximum_end_radius = std::max(maximum_end_radius, upper_radius);
        minimum_layer_thickness = std::min(
            minimum_layer_thickness, upper_radius-anchor_radius);
        maximum_layer_thickness = std::max(
            maximum_layer_thickness, upper_radius-anchor_radius);
        minimum_end_temperature = std::min(
            minimum_end_temperature, last_valid_temperature);
        maximum_end_temperature = std::max(
            maximum_end_temperature, last_valid_temperature);
        state.density = 0.0;
        state.pressure = 0.0;
        state.enthalpy = 0.0;
        state.temperature = 0.0;
        state.radiative_fraction = 0.0;
      } else {
        state.density = density;
        state.pressure = total_pressure;
        state.temperature = temperature;
        state.radiative_fraction = 1.0;
        last_valid_temperature = temperature;
      }
    }
    if (!ended && Globals::my_rank == 0) {
      const scf_map::State& final_state = profile.state(
          profile.radial_points()-1, angular);
      std::cout << std::scientific << std::setprecision(8)
                << "[SCF_RADIATIVE_SURFACE_NO_END] angular=" << angular
                << " mu=" << mu
                << " target_radius_cm=" << target_radius
                << " final_radius_cm=" << profile.maximum_radius()
                << " final_density_g_cm3=" << final_state.density
                << " final_temperature_k=" << final_state.temperature
                << " final_pressure_dyn_cm2=" << final_state.pressure
                << std::endl;
    }
    Require(ended, "radiative surface does not reach the atmosphere in-domain");
    ++rebuilt_rays;
  }
  if (Globals::my_rank == 0) {
    std::cout << std::scientific << std::setprecision(8)
              << "[SCF_RADIATIVE_SURFACE] rays=" << rebuilt_rays
              << " match_density_g_cm3=" << radiative_surface_match_density
              << " superadiabatic_peak="
              << radiative_surface_superadiabatic_peak
              << " superadiabatic_width_fraction="
              << radiative_surface_superadiabatic_width
              << " end_radius_min_cm=" << minimum_end_radius
              << " end_radius_max_cm=" << maximum_end_radius
              << " layer_thickness_min_cm=" << minimum_layer_thickness
              << " layer_thickness_max_cm=" << maximum_layer_thickness
              << " anchor_temperature_min_k=" << minimum_anchor_temperature
              << " anchor_temperature_max_k=" << maximum_anchor_temperature
              << " end_temperature_min_k=" << minimum_end_temperature
              << " end_temperature_max_k=" << maximum_end_temperature
              << " anchor_rad_flux_fraction_min="
              << minimum_anchor_radiation_flux_fraction
              << " anchor_rad_flux_fraction_max="
              << maximum_anchor_radiation_flux_fraction
              << " convective_substeps=" << convective_substeps
              << " radiative_substeps=" << radiative_substeps
              << " max_substeps_per_interval="
              << maximum_substeps_per_interval
              << " luminosity_erg_s=" << luminosity << std::endl;
  }
}
#endif

Real AdiabaticSoundSpeedSquared(MeshBlock* block, Real density,
                                Real pressure) {
#if GENERAL_EOS
  return block->peos->AsqFromRhoP(density, pressure);
#else
  (void) block;
  return gamma_gas*pressure/density;
#endif
}

#if NRMGFLD_ENABLED
Real GasTemperatureCgs(MeshBlock* block, Real density_code,
                       Real pressure_code) {
#if GENERAL_EOS
  const Real gas_energy = block->peos->EgasFromRhoP(
      density_code, pressure_code);
  const Real temperature = block->peos->TempFromRhoEg(
      density_code, gas_energy)*temperature_unit;
  Require(std::isfinite(gas_energy) && gas_energy > 0.0
              && std::isfinite(temperature) && temperature > 0.0,
          "tabulated EOS returned an invalid gas temperature");
  return temperature;
#else
  (void) block;
  return pressure_code*pressure_unit*mean_molecular_weight
      /(density_code*rho_unit*scf_map::kGasConstantCgs);
#endif
}

struct LteSplit {
  Real temperature;
  Real gas_energy;
  Real gas_pressure;
  Real radiation_energy;
};

LteSplit SplitTotalPressureLte(MeshBlock* block, Real density_cgs,
                               Real total_pressure_cgs) {
  const Real density = density_cgs/rho_unit;
  const Real total_pressure = total_pressure_cgs/pressure_unit;
#if GENERAL_EOS
  auto evaluate = [block, density](Real gas_energy, LteSplit* state) {
    if (!std::isfinite(gas_energy) || gas_energy <= 0.0) return false;
    const Real gas_pressure = block->peos->PresFromRhoEg(density, gas_energy);
    const Real temperature_cgs = block->peos->TempFromRhoEg(
        density, gas_energy)*temperature_unit;
    const Real radiation_energy = scf_map::kRadiationConstantCgs
        *std::pow(temperature_cgs, 4)/pressure_unit;
    if (!std::isfinite(gas_pressure) || gas_pressure <= 0.0
        || !std::isfinite(temperature_cgs) || temperature_cgs <= 0.0
        || !std::isfinite(radiation_energy)) return false;
    state->temperature = temperature_cgs;
    state->gas_energy = gas_energy;
    state->gas_pressure = gas_pressure;
    state->radiation_energy = radiation_energy;
    return true;
  };

  Real lower_energy = block->peos->EgasFromRhoT(
      density, lte_temperature_min/temperature_unit);
  Real upper_energy = block->peos->EgasFromRhoP(density, total_pressure);
  LteSplit lower_state{}, upper_state{};
  bool bracketed = evaluate(lower_energy, &lower_state)
      && evaluate(upper_energy, &upper_state);
  Real lower_residual = bracketed ? lower_state.gas_pressure
      +lower_state.radiation_energy/3.0-total_pressure : 0.0;
  Real upper_residual = bracketed ? upper_state.gas_pressure
      +upper_state.radiation_energy/3.0-total_pressure : 0.0;
  bracketed = bracketed && lower_residual <= 0.0 && upper_residual >= 0.0;
  if (!bracketed) {
    std::stringstream message;
    message << std::scientific << std::setprecision(16)
            << "unable to split tabulated-EOS LTE pressure: rho_cgs="
            << density_cgs << " Ptot_cgs=" << total_pressure_cgs
            << " Tmin=" << lte_temperature_min
            << " Tmax=" << lte_temperature_max
            << " lower_energy=" << lower_energy
            << " upper_energy=" << upper_energy
            << " lower_residual=" << lower_residual
            << " upper_residual=" << upper_residual;
    Require(false, message.str());
  }
  for (int iteration = 0; iteration < 64; ++iteration) {
    const Real middle_energy = std::sqrt(lower_energy*upper_energy);
    LteSplit middle_state{};
    Require(evaluate(middle_energy, &middle_state),
            "tabulated EOS became invalid inside an LTE pressure bracket");
    const Real residual = middle_state.gas_pressure
        +middle_state.radiation_energy/3.0-total_pressure;
    if (residual < 0.0) {
      lower_energy = middle_energy;
    } else {
      upper_energy = middle_energy;
      upper_state = middle_state;
    }
  }
  Require(upper_state.temperature <= lte_temperature_max,
          "tabulated-EOS LTE solution exceeds lte_temperature_max_k");
  return upper_state;
#else
  const Real temperature = scf_map::GasRadiationTemperature(
      density_cgs, total_pressure_cgs, mean_molecular_weight);
  const Real radiation_energy_cgs = scf_map::kRadiationConstantCgs
      *std::pow(temperature, 4);
  const Real gas_pressure_cgs = std::max(
      total_pressure_cgs-radiation_energy_cgs/3.0,
      atmosphere_pressure_floor);
  return {temperature, gas_pressure_cgs/(gamma_gas-1.0)/pressure_unit,
          gas_pressure_cgs/pressure_unit,
          radiation_energy_cgs/pressure_unit};
#endif
}

struct SurfaceCellRadiativeAverage {
  Real gas_energy;
  Real radiation_energy;
  Real density_temperature;
};

SurfaceCellRadiativeAverage PointwiseSurfaceCellAverage(
    MeshBlock* block, Real x_lower, Real x_upper,
    Real y_lower, Real y_upper, Real z_lower, Real z_upper,
    const std::vector<double>& nodes, const std::vector<double>& weights) {
  SurfaceCellRadiativeAverage average{};
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    const Real z = 0.5*((z_upper+z_lower)
        +nodes[k]*(z_upper-z_lower));
    for (std::size_t j = 0; j < nodes.size(); ++j) {
      const Real y = 0.5*((y_upper+y_lower)
          +nodes[j]*(y_upper-y_lower));
      for (std::size_t i = 0; i < nodes.size(); ++i) {
        const Real x = 0.5*((x_upper+x_lower)
            +nodes[i]*(x_upper-x_lower));
        const Real weight = weights[i]*weights[j]*weights[k]/8.0;
        Real atmosphere_rho = 0.0, atmosphere_gas_pressure = 0.0;
        scf_map::AtmosphereState(
            atmosphere_model, x, y, z,
            &atmosphere_rho, &atmosphere_gas_pressure);
        const scf_map::State source = profile.Interpolate(std::hypot(x,y), z);
        const bool stellar = source.density > atmosphere_rho
            && source.pressure > atmosphere_gas_pressure;
        const Real density_cgs = stellar ? source.density : atmosphere_rho;
        const Real density_code = density_cgs/rho_unit;
        Real temperature = 0.0;
        Real gas_energy = 0.0;
        Real radiation_energy = external_radiation_energy_code;
        if (stellar) {
          temperature = source.temperature;
          Require(std::isfinite(temperature) && temperature > 0.0,
                  "stellar surface quadrature point has invalid temperature");
#if GENERAL_EOS
          gas_energy = block->peos->EgasFromRhoT(
              density_code, temperature/temperature_unit);
#else
          const Real radiation_pressure = scf_map::kRadiationConstantCgs
              *std::pow(temperature,4)/3.0;
          const Real gas_pressure = std::max(
              source.pressure-radiation_pressure,
              atmosphere_pressure_floor);
          gas_energy = gas_pressure/pressure_unit/(gamma_gas-1.0);
#endif
          radiation_energy = scf_map::kRadiationConstantCgs
              *std::pow(temperature,4)/pressure_unit;
        } else {
          const Real pressure_code = atmosphere_gas_pressure/pressure_unit;
#if GENERAL_EOS
          gas_energy = block->peos->EgasFromRhoP(
              density_code, pressure_code);
#else
          gas_energy = pressure_code/(gamma_gas-1.0);
#endif
          temperature = GasTemperatureCgs(
              block, density_code, pressure_code);
        }
        Require(std::isfinite(gas_energy) && gas_energy > 0.0
                    && std::isfinite(radiation_energy)
                    && radiation_energy >= 0.0,
                "surface quadrature produced an invalid radiation split");
        average.gas_energy += weight*gas_energy;
        average.radiation_energy += weight*radiation_energy;
        average.density_temperature += weight*density_cgs*temperature;
      }
    }
  }
  return average;
}
#endif

Real MonopolePotentialCode(Real x, Real y, Real z) {
  const Real radius = std::sqrt(x*x+y*y+z*z);
  return radius > 0.0 ? -atmosphere_monopole_gm
      /(velocity_unit*velocity_unit*radius*length_unit) : 0.0;
}

Real CorePotentialCode(Real x, Real y, Real z) {
  const Real radius = std::sqrt(x*x+y*y+z*z);
  return scf_core::Potential(radius, core_gm_code, core_support_radius_code);
}

void CoreAccelerationCode(Coordinates* coordinates, int k, int j, int i,
                          Real* ax, Real* ay, Real* az) {
  const Real x = coordinates->x1v(i);
  const Real y = coordinates->x2v(j);
  const Real z = coordinates->x3v(k);
  *ax = -(CorePotentialCode(coordinates->x1v(i+1), y, z)
          -CorePotentialCode(coordinates->x1v(i-1), y, z))
      /(coordinates->x1v(i+1)-coordinates->x1v(i-1));
  *ay = -(CorePotentialCode(x, coordinates->x2v(j+1), z)
          -CorePotentialCode(x, coordinates->x2v(j-1), z))
      /(coordinates->x2v(j+1)-coordinates->x2v(j-1));
  *az = -(CorePotentialCode(x, y, coordinates->x3v(k+1))
          -CorePotentialCode(x, y, coordinates->x3v(k-1)))
      /(coordinates->x3v(k+1)-coordinates->x3v(k-1));
}

void AtmosphereGravityMask(AthenaArray<Real>& source,
                           int is, int ie, int js, int je,
                           int ks, int ke, const MGCoordinates& coordinates) {
  for (int k = ks; k <= ke; ++k) {
    const Real z = coordinates.x3v(k)*length_unit;
    for (int j = js; j <= je; ++j) {
      const Real y = coordinates.x2v(j)*length_unit;
      for (int i = is; i <= ie; ++i) {
        const Real x = coordinates.x1v(i)*length_unit;
        double density = 0.0, pressure = 0.0;
        scf_map::AtmosphereState(atmosphere_model, x, y, z,
                                 &density, &pressure);
        source(k,j,i) = std::max(
            static_cast<Real>(0.0),
            source(k,j,i)-four_pi_gravity_code*density/rho_unit);
      }
    }
  }
}

void CoreGravitySource(MeshBlock* block, const Real time, const Real dt,
                       const AthenaArray<Real>& primitive,
                       const AthenaArray<Real>&, const AthenaArray<Real>&,
                       AthenaArray<Real>& conserved, AthenaArray<Real>&) {
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const Real x = block->pcoord->x1v(i);
        const Real y = block->pcoord->x2v(j);
        const Real z = block->pcoord->x3v(k);
        const Real phi = CorePotentialCode(x,y,z);
        const Real phi1_l = CorePotentialCode(block->pcoord->x1v(i-1),y,z);
        const Real phi1_r = CorePotentialCode(block->pcoord->x1v(i+1),y,z);
        const Real phi2_l = CorePotentialCode(x,block->pcoord->x2v(j-1),z);
        const Real phi2_r = CorePotentialCode(x,block->pcoord->x2v(j+1),z);
        const Real phi3_l = CorePotentialCode(x,y,block->pcoord->x3v(k-1));
        const Real phi3_r = CorePotentialCode(x,y,block->pcoord->x3v(k+1));
        const Real ax = -(phi1_r-phi1_l)
            /(block->pcoord->x1v(i+1)-block->pcoord->x1v(i-1));
        const Real ay = -(phi2_r-phi2_l)
            /(block->pcoord->x2v(j+1)-block->pcoord->x2v(j-1));
        const Real az = -(phi3_r-phi3_l)
            /(block->pcoord->x3v(k+1)-block->pcoord->x3v(k-1));
        const Real density = primitive(IDN,k,j,i);
        const Real dpx = dt*density*ax;
        const Real dpy = dt*density*ay;
        const Real dpz = dt*density*az;
        conserved(IM1,k,j,i) += dpx;
        conserved(IM2,k,j,i) += dpy;
        conserved(IM3,k,j,i) += dpz;
        // Use the same face-mass-flux work discretization as Athena++
        // self-gravity.  For this static potential it makes the exchange
        // between gas energy and integral(rho*Phi_core) conservative apart
        // from boundary and AMR reflux errors.
        const Real dphi1_l = -(phi-phi1_l);
        const Real dphi1_r = -(phi1_r-phi);
        conserved(IEN,k,j,i) += 0.5*dt/block->pcoord->dx1v(i)
            *(block->phydro->flux[X1DIR](IDN,k,j,i)*dphi1_l
              +block->phydro->flux[X1DIR](IDN,k,j,i+1)*dphi1_r);
        if (block->block_size.nx2 > 1) {
          const Real dphi2_l = -(phi-phi2_l);
          const Real dphi2_r = -(phi2_r-phi);
          conserved(IEN,k,j,i) += 0.5*dt/block->pcoord->dx2v(j)
              *(block->phydro->flux[X2DIR](IDN,k,j,i)*dphi2_l
                +block->phydro->flux[X2DIR](IDN,k,j+1,i)*dphi2_r);
        }
        if (block->block_size.nx3 > 1) {
          const Real dphi3_l = -(phi-phi3_l);
          const Real dphi3_r = -(phi3_r-phi);
          conserved(IEN,k,j,i) += 0.5*dt/block->pcoord->dx3v(k)
              *(block->phydro->flux[X3DIR](IDN,k,j,i)*dphi3_l
                +block->phydro->flux[X3DIR](IDN,k+1,j,i)*dphi3_r);
        }
        if (core_luminosity_code > 0.0) {
          const Real radius = std::sqrt(x*x+y*y+z*z);
          const Real weight = scf_luminosity::Weight(
              radius, luminosity_heating_radius_code);
          conserved(IEN,k,j,i) += dt*core_luminosity_code
              *scf_luminosity::Ramp(time, luminosity_ramp_start,
                                    luminosity_ramp_duration)*weight
              /luminosity_kernel_normalization_code;
        }
      }
    }
  }
}

void HydrostaticOpenBoundary(MeshBlock* block, Coordinates* coordinates,
                             AthenaArray<Real>& primitive,
                             int axis, bool inner,
                             int is, int ie, int js, int je,
                             int ks, int ke, int ngh) {
  int lower[3] = {is, js, ks};
  int upper[3] = {ie, je, ke};
  const int reference = inner ? lower[axis] : upper[axis];
  lower[axis] = inner ? reference-ngh : reference+1;
  upper[axis] = inner ? reference-1 : reference+ngh;
  for (int k = lower[2]; k <= upper[2]; ++k) {
    for (int j = lower[1]; j <= upper[1]; ++j) {
      for (int i = lower[0]; i <= upper[0]; ++i) {
        int q[3] = {i, j, k};
        q[axis] = reference;
        const Real x = coordinates->x1v(i);
        const Real y = coordinates->x2v(j);
        const Real z = coordinates->x3v(k);
        const Real xr = coordinates->x1v(q[0]);
        const Real yr = coordinates->x2v(q[1]);
        const Real zr = coordinates->x3v(q[2]);
        const Real delta_phi = MonopolePotentialCode(x,y,z)
            -MonopolePotentialCode(xr,yr,zr);
        Real factor = 1.0;
        if (isothermal_atmosphere) {
          factor = std::exp(std::max(
              static_cast<Real>(-80.0), std::min(static_cast<Real>(0.0),
              -delta_phi/(atmosphere_sound_speed_squared
                          /(velocity_unit*velocity_unit)))));
        }
        for (int variable = 0; variable < NHYDRO; ++variable) {
          primitive(variable,k,j,i) = primitive(variable,q[2],q[1],q[0]);
        }
        const Real density_reference = primitive(IDN,q[2],q[1],q[0]);
        primitive(IDN,k,j,i) = std::max(
            atmosphere_density_floor/rho_unit, density_reference*factor);
        primitive(IPR,k,j,i) = std::max(
            atmosphere_pressure_floor/pressure_unit,
            primitive(IPR,q[2],q[1],q[0])
                *primitive(IDN,k,j,i)/density_reference);
        const int normal_velocity = IVX+axis;
        if ((inner && primitive(normal_velocity,k,j,i) > 0.0)
            || (!inner && primitive(normal_velocity,k,j,i) < 0.0)) {
          primitive(normal_velocity,k,j,i) = 0.0;
        }
        for (int scalar = 0; scalar < NSCALARS; ++scalar) {
          block->pscalars->r(scalar,k,j,i) = 0.0;
        }
      }
    }
  }
}

#define SCF_HYDRO_BOUNDARY(NAME, AXIS, INNER) \
void NAME(MeshBlock* block, Coordinates* coordinates, AthenaArray<Real>& primitive, \
          FaceField&, Real, Real, int is, int ie, int js, int je, \
          int ks, int ke, int ngh) { \
  HydrostaticOpenBoundary(block, coordinates, primitive, AXIS, INNER, \
                          is, ie, js, je, ks, ke, ngh); \
}
SCF_HYDRO_BOUNDARY(InnerX1, 0, true)
SCF_HYDRO_BOUNDARY(OuterX1, 0, false)
SCF_HYDRO_BOUNDARY(InnerX2, 1, true)
SCF_HYDRO_BOUNDARY(OuterX2, 1, false)
SCF_HYDRO_BOUNDARY(InnerX3, 2, true)
SCF_HYDRO_BOUNDARY(OuterX3, 2, false)
#undef SCF_HYDRO_BOUNDARY

#if NRMGFLD_ENABLED
void RadiationBoundary(AthenaArray<Real>& radiation,
                       AthenaArray<Real>* gas_energy, int axis, bool inner,
                       int is, int ie, int js, int je,
                       int ks, int ke, int ngh) {
  int lower[3] = {is, js, ks};
  int upper[3] = {ie, je, ke};
  const int reference = inner ? lower[axis] : upper[axis];
  lower[axis] = inner ? reference-ngh : reference+1;
  upper[axis] = inner ? reference-1 : reference+ngh;
  for (int k = lower[2]; k <= upper[2]; ++k) {
    for (int j = lower[1]; j <= upper[1]; ++j) {
      for (int i = lower[0]; i <= upper[0]; ++i) {
        int q[3] = {i, j, k};
        q[axis] = reference;
        radiation(k,j,i) = radiation(q[2],q[1],q[0]);
        if (gas_energy != nullptr) {
          (*gas_energy)(k,j,i) = (*gas_energy)(q[2],q[1],q[0]);
        }
      }
    }
  }
}

void CorrectionBoundary(AthenaArray<Real>& correction, int variables,
                        int axis, bool inner, int is, int ie, int js, int je,
                        int ks, int ke, int ngh) {
  int lower[3] = {is, js, ks};
  int upper[3] = {ie, je, ke};
  const int reference = inner ? lower[axis] : upper[axis];
  lower[axis] = inner ? reference-ngh : reference+1;
  upper[axis] = inner ? reference-1 : reference+ngh;
  for (int n = 0; n < variables; ++n) {
    for (int k = lower[2]; k <= upper[2]; ++k) {
      for (int j = lower[1]; j <= upper[1]; ++j) {
        for (int i = lower[0]; i <= upper[0]; ++i) {
          correction(n,k,j,i) = 0.0;
        }
      }
    }
  }
}

#define SCF_RADIATION_BOUNDARIES(TAG, AXIS, INNER) \
void FLD##TAG(MeshBlock*, Coordinates*, FLD*, const AthenaArray<Real>&, \
              AthenaArray<Real>& radiation, Real, Real, \
              int is, int ie, int js, int je, int ks, int ke, int ngh) { \
  RadiationBoundary(radiation, nullptr, AXIS, INNER, \
                    is, ie, js, je, ks, ke, ngh); \
} \
void NR##TAG(MeshBlock*, AthenaArray<Real>& radiation, \
             AthenaArray<Real>& gas_energy, Coordinates*, \
             const AthenaArray<Real>&, Real, Real, \
             int is, int ie, int js, int je, int ks, int ke, int ngh) { \
  RadiationBoundary(radiation, &gas_energy, AXIS, INNER, \
                    is, ie, js, je, ks, ke, ngh); \
} \
void MG##TAG(AthenaArray<Real>& correction, Real, int variables, \
             int is, int ie, int js, int je, int ks, int ke, int ngh, \
             const MGCoordinates&) { \
  CorrectionBoundary(correction, variables, AXIS, INNER, \
                     is, ie, js, je, ks, ke, ngh); \
}
SCF_RADIATION_BOUNDARIES(IX1, 0, true)
SCF_RADIATION_BOUNDARIES(OX1, 0, false)
SCF_RADIATION_BOUNDARIES(IX2, 1, true)
SCF_RADIATION_BOUNDARIES(OX2, 1, false)
SCF_RADIATION_BOUNDARIES(IX3, 2, true)
SCF_RADIATION_BOUNDARIES(OX3, 2, false)
#undef SCF_RADIATION_BOUNDARIES

void Opacity(MeshBlock* block, AthenaArray<Real>& radiation,
             AthenaArray<Real>& primitive) {
  (void) radiation;
  for (int k = block->ks-NGHOST; k <= block->ke+NGHOST; ++k) {
    for (int j = block->js-NGHOST; j <= block->je+NGHOST; ++j) {
      for (int i = block->is-NGHOST; i <= block->ie+NGHOST; ++i) {
        const Real density = std::max(
            primitive(IDN,k,j,i)*rho_unit, atmosphere_density_floor);
        const Real gas_pressure = std::max(
            primitive(IPR,k,j,i)*pressure_unit, atmosphere_pressure_floor);
        const Real temperature = GasTemperatureCgs(
            block, density/rho_unit, gas_pressure/pressure_unit);
        const Real planck = opacity_table->GetOpacity(
            RadFLD::SIGMA_P, density, temperature);
        const Real rosseland = opacity_table->GetOpacity(
            RadFLD::SIGMA_R, density, temperature);
        const Real x = block->pcoord->x1v(i)*length_unit;
        const Real y = block->pcoord->x2v(j)*length_unit;
        const Real z = block->pcoord->x3v(k)*length_unit;
        const Real cylindrical_radius = std::hypot(x,y);
        const Real radius = std::hypot(cylindrical_radius,z);
        const Real ellipsoidal_radius = std::sqrt(
            SQR(cylindrical_radius/planck_taper_radius)
            +SQR(z/planck_taper_polar_radius));
        const Real surface_radius_along_ray = ellipsoidal_radius > 0.0
            ? radius/ellipsoidal_radius : planck_taper_radius;
        const Real taper_distance =
            (ellipsoidal_radius-1.0)*surface_radius_along_ray;
        Real planck_weight = 1.0;
        if (planck_taper_enabled && taper_distance > 0.0) {
          planck_weight = 0.0;
          if (planck_taper_width > 0.0
              && taper_distance < planck_taper_width) {
            const Real fraction = taper_distance/planck_taper_width;
            planck_weight = 0.5*(1.0+std::cos(PI*fraction));
          }
        }
        block->prfld->sigma_p(k,j,i) = std::max(
            planck_weight*planck*density*length_unit, TINY_NUMBER);
        block->prfld->sigma_r(k,j,i) = std::max(
            rosseland*density*length_unit, TINY_NUMBER);
      }
    }
  }
}

Real RadiationStartupTimeStep(MeshBlock* block) {
  if (radiation_startup_dt_cap > 0.0
      && block->pmy_mesh->time < radiation_startup_dt_end) {
    return radiation_startup_dt_cap;
  }
  return std::numeric_limits<Real>::max();
}
#endif

void UpdateGravityDiagnostics(MeshBlock* block) {
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const Real density = block->phydro->w(IDN,k,j,i);
        const Real dpx = (block->phydro->w(IPR,k,j,i+1)
                         -block->phydro->w(IPR,k,j,i-1))
            /(block->pcoord->x1v(i+1)-block->pcoord->x1v(i-1));
        const Real dpy = (block->phydro->w(IPR,k,j+1,i)
                         -block->phydro->w(IPR,k,j-1,i))
            /(block->pcoord->x2v(j+1)-block->pcoord->x2v(j-1));
        const Real dpz = (block->phydro->w(IPR,k+1,j,i)
                         -block->phydro->w(IPR,k-1,j,i))
            /(block->pcoord->x3v(k+1)-block->pcoord->x3v(k-1));
        const Real apx = -dpx/density;
        const Real apy = -dpy/density;
        const Real apz = -dpz/density;
        const Real asx = -(block->pgrav->phi(k,j,i+1)
                          -block->pgrav->phi(k,j,i-1))
            /(block->pcoord->x1v(i+1)-block->pcoord->x1v(i-1));
        const Real asy = -(block->pgrav->phi(k,j+1,i)
                          -block->pgrav->phi(k,j-1,i))
            /(block->pcoord->x2v(j+1)-block->pcoord->x2v(j-1));
        const Real asz = -(block->pgrav->phi(k+1,j,i)
                          -block->pgrav->phi(k-1,j,i))
            /(block->pcoord->x3v(k+1)-block->pcoord->x3v(k-1));
        Real acx, acy, acz;
        CoreAccelerationCode(block->pcoord, k, j, i, &acx, &acy, &acz);
        const Real x = block->pcoord->x1v(i);
        const Real y = block->pcoord->x2v(j);
        const Real z = block->pcoord->x3v(k);
        const Real centrifugal_x = angular_velocity_code*angular_velocity_code*x;
        const Real centrifugal_y = angular_velocity_code*angular_velocity_code*y;
        const Real residual_x = apx+asx+acx+centrifugal_x;
        const Real residual_y = apy+asy+acy+centrifugal_y;
        const Real residual_z = apz+asz+acz;
        const Real pressure_acceleration = std::sqrt(apx*apx+apy*apy+apz*apz);
        const Real gravity_acceleration = std::sqrt(
            SQR(asx+acx)+SQR(asy+acy)+SQR(asz+acz));
        const Real centrifugal_acceleration = std::sqrt(
            centrifugal_x*centrifugal_x+centrifugal_y*centrifugal_y);
#if NRMGFLD_ENABLED
        Real arx = 0.0, ary = 0.0, arz = 0.0;
        block->prfld->RadiationAcceleration(
            k, j, i, density, &arx, &ary, &arz);
        const Real radiation_acceleration =
            std::sqrt(arx*arx+ary*ary+arz*arz);
        const Real full_residual_x = residual_x+arx;
        const Real full_residual_y = residual_y+ary;
        const Real full_residual_z = residual_z+arz;
        const Real full_force_residual = std::sqrt(
            full_residual_x*full_residual_x
            +full_residual_y*full_residual_y
            +full_residual_z*full_residual_z);
#endif
        const scf_map::State source = profile.Interpolate(
            std::hypot(x,y)*length_unit, z*length_unit);
        block->user_out_var(3,k,j,i) = block->pgrav->phi(k,j,i);
        block->user_out_var(4,k,j,i) = CorePotentialCode(x,y,z);
        block->user_out_var(5,k,j,i) = source.gas_potential
            /(velocity_unit*velocity_unit);
        block->user_out_var(6,k,j,i) = block->pgrav->phi(k,j,i)
            -block->user_out_var(5,k,j,i);
        block->user_out_var(7,k,j,i) = std::sqrt(
            residual_x*residual_x+residual_y*residual_y+residual_z*residual_z);
        block->user_out_var(8,k,j,i) = pressure_acceleration+gravity_acceleration
            +centrifugal_acceleration;
        block->user_out_var(9,k,j,i) = pressure_acceleration;
        block->user_out_var(10,k,j,i) = gravity_acceleration;
        block->user_out_var(11,k,j,i) = density*(block->phydro->w(IVX,k,j,i)*acx
            +block->phydro->w(IVY,k,j,i)*acy+block->phydro->w(IVZ,k,j,i)*acz);
        block->user_out_var(12,k,j,i) = density*(x*(asy+acy)-y*(asx+acx));
#if NRMGFLD_ENABLED
        block->user_out_var(16,k,j,i) = radiation_acceleration;
        block->user_out_var(17,k,j,i) = full_force_residual;
        block->user_out_var(18,k,j,i) = pressure_acceleration
            +radiation_acceleration+gravity_acceleration
            +centrifugal_acceleration;
#endif
      }
    }
  }
}

Real HistoryMass(MeshBlock* block, int) {
  Real total = 0.0;
  const Real scale = rho_unit*std::pow(length_unit, 3);
  for (int k = block->ks; k <= block->ke; ++k)
    for (int j = block->js; j <= block->je; ++j)
      for (int i = block->is; i <= block->ie; ++i)
        total += block->phydro->u(IDN,k,j,i)
            *block->pcoord->GetCellVolume(k,j,i)*scale;
  return total;
}

Real HistoryCoreLuminosity(MeshBlock* block, int) {
  Real total_code = 0.0;
  if (core_luminosity_code <= 0.0) return total_code;
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const Real x = block->pcoord->x1v(i);
        const Real y = block->pcoord->x2v(j);
        const Real z = block->pcoord->x3v(k);
        const Real radius = std::sqrt(x*x+y*y+z*z);
        total_code += core_luminosity_code
            *scf_luminosity::Ramp(block->pmy_mesh->time,
                                  luminosity_ramp_start, luminosity_ramp_duration)
            *scf_luminosity::Weight(radius, luminosity_heating_radius_code)
            /luminosity_kernel_normalization_code
            *block->pcoord->GetCellVolume(k,j,i);
      }
    }
  }
  return total_code*pressure_unit*std::pow(length_unit,3)/time_unit;
}

Real HistoryMeshLevel(MeshBlock* block, int output) {
  const int relative_level = block->loc.level-root_logical_level;
  return relative_level == output-kMeshBlockHistoryStart ? 1.0 : 0.0;
}

Real HistoryWenozCells(MeshBlock* block, int output) {
  const AthenaArray<int>& mask = block->phydro->GetTroubledCellMask();
  const Hydro::TroubledCellMaskBounds& bounds =
      block->phydro->GetTroubledCellMaskBounds();
  if (mask.GetDim1() == 0 || bounds.il > bounds.iu || bounds.jl > bounds.ju
      || bounds.kl > bounds.ku) return 0.0;
  if (output == kWenozHistoryStart+1) {
    return static_cast<Real>(block->phydro->GetWenozSensorFallbackCells());
  }
  if (output == kWenozHistoryStart+2) {
    return static_cast<Real>(block->phydro->GetWenozAmrFallbackCells());
  }
  const int relative_level = block->loc.level-root_logical_level;
  if (output >= kWenozLevelHistoryStart
      && output < kWenozLevelHistoryStart+kTrackedMeshLevels
      && output != kWenozLevelHistoryStart+relative_level) return 0.0;
  Real total = 0.0;
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const bool available = i >= bounds.il && i <= bounds.iu
            && j >= bounds.jl && j <= bounds.ju
            && k >= bounds.kl && k <= bounds.ku;
        if (output == kWenozHistoryStart && available) total += 1.0;
        if (output == kWenozHistoryStart+3 && available && mask(k,j,i) != 0) {
          total += 1.0;
        }
        if (output == kWenozLevelHistoryStart+relative_level
            && available && mask(k,j,i) != 0) total += 1.0;
      }
    }
  }
  return total;
}

Real HistoryWenozFallbackMass(MeshBlock* block, int) {
  const AthenaArray<int>& mask = block->phydro->GetTroubledCellMask();
  const Hydro::TroubledCellMaskBounds& bounds =
      block->phydro->GetTroubledCellMaskBounds();
  if (mask.GetDim1() == 0 || bounds.il > bounds.iu || bounds.jl > bounds.ju
      || bounds.kl > bounds.ku) return 0.0;
  Real total = 0.0;
  const Real scale = rho_unit*std::pow(length_unit, 3);
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const bool available = i >= bounds.il && i <= bounds.iu
            && j >= bounds.jl && j <= bounds.ju
            && k >= bounds.kl && k <= bounds.ku;
        if (available && mask(k,j,i) != 0) {
          total += block->pscalars->s(0,k,j,i)
              *block->pcoord->GetCellVolume(k,j,i)*scale;
        }
      }
    }
  }
  return total;
}

Real HistoryStellarMass(MeshBlock* block, int) {
  Real total = 0.0;
#if NSCALARS > 0
  const Real scale = rho_unit*std::pow(length_unit, 3);
  for (int k = block->ks; k <= block->ke; ++k)
    for (int j = block->js; j <= block->je; ++j)
      for (int i = block->is; i <= block->ie; ++i)
        total += block->pscalars->s(0,k,j,i)
            *block->pcoord->GetCellVolume(k,j,i)*scale;
#endif
  return total;
}

Real HistoryAngularMomentum(MeshBlock* block, int) {
  Real total = 0.0;
  const Real scale = rho_unit*velocity_unit*std::pow(length_unit, 4);
  for (int k = block->ks; k <= block->ke; ++k)
    for (int j = block->js; j <= block->je; ++j)
      for (int i = block->is; i <= block->ie; ++i) {
        const Real x = block->pcoord->x1v(i);
        const Real y = block->pcoord->x2v(j);
        total += (x*block->phydro->u(IM2,k,j,i)
                 -y*block->phydro->u(IM1,k,j,i))
            *block->pcoord->GetCellVolume(k,j,i)*scale;
      }
  return total;
}

Real HistoryTotalEnergy(MeshBlock* block, int) {
  Real total = 0.0;
  const Real scale = pressure_unit*std::pow(length_unit, 3);
  for (int k = block->ks; k <= block->ke; ++k)
    for (int j = block->js; j <= block->je; ++j)
      for (int i = block->is; i <= block->ie; ++i)
        total += block->phydro->u(IEN,k,j,i)
            *block->pcoord->GetCellVolume(k,j,i)*scale;
  return total;
}

#if NRMGFLD_ENABLED
// Read-only transport diagnostics. Boundary flux uses the same Marshak law
// as NRFLD.cpp. Shell fluxes are finite-width volume averages, not conservative
// AMR face sums; gas enthalpy includes bulk advection, not just convection.
Real HistoryTransportBudget(MeshBlock* block, int output) {
  const int index = output-kTransportHistoryStart;
  const auto& er = block->prfld->u_rad;
  const auto& d = block->prfld->marshak_dface_all;
  const auto& u = block->phydro->u;
  const RegionSize& bs = block->block_size;
  const RegionSize& ms = block->pmy_mesh->mesh_size;
  const bool edge[6] = {bs.x1min == ms.x1min, bs.x1max == ms.x1max,
      bs.x2min == ms.x2min, bs.x2max == ms.x2max,
      bs.x3min == ms.x3min, bs.x3max == ms.x3max};
  const Real rsun = 6.957e10/length_unit;
  const Real radii[3] = {400.0*rsun, 800.0*rsun, 1100.0*rsun};
  const Real width = 100.0*rsun;
  Real sum = 0.0;
  for (int k=block->ks; k<=block->ke; ++k)
    for (int j=block->js; j<=block->je; ++j)
      for (int i=block->is; i<=block->ie; ++i) {
        const Real dx[3] = {block->pcoord->dx1f(i), block->pcoord->dx2f(j),
                           block->pcoord->dx3f(k)};
        const Real volume = block->pcoord->GetCellVolume(k,j,i);
        if (index == 0) {
          const bool cell_edge[6] = {i==block->is, i==block->ie,
              j==block->js, j==block->je, k==block->ks, k==block->ke};
          for (int f=0; f<6; ++f) if (edge[f] && cell_edge[f]) {
            const Real df = std::max(d(f,k,j,i), TINY_NUMBER);
            const Real ac = block->prfld->marshak_top_alpha*block->prfld->c_ph;
            const Real flux = ac*df/(df+ac*0.5*dx[f/2])
                *(er(k,j,i)-block->prfld->marshak_top_erad_ext);
            sum += flux*volume/dx[f/2];
          }
          continue;
        }
        const int shell = (index-1)/3;
        const int quantity = (index-1)%3;
        const Real x[3] = {block->pcoord->x1v(i), block->pcoord->x2v(j),
                          block->pcoord->x3v(k)};
        const Real r = std::sqrt(SQR(x[0])+SQR(x[1])+SQR(x[2]));
        if (std::abs(r-radii[shell]) >= width*0.5) continue;
        const Real rho = u(IDN,k,j,i);
        const Real vr = (x[0]*u(IM1,k,j,i)+x[1]*u(IM2,k,j,i)
                         +x[2]*u(IM3,k,j,i))/(rho*r);
        Real flux = rho*vr;
        if (quantity == 0) {
          const Real grad[6] = {
            (er(k,j,i)-std::max(er(k,j,i-1), TINY_NUMBER))/dx[0],
            (std::max(er(k,j,i+1), TINY_NUMBER)-er(k,j,i))/dx[0],
            (er(k,j,i)-std::max(er(k,j-1,i), TINY_NUMBER))/dx[1],
            (std::max(er(k,j+1,i), TINY_NUMBER)-er(k,j,i))/dx[1],
            (er(k,j,i)-std::max(er(k-1,j,i), TINY_NUMBER))/dx[2],
            (std::max(er(k+1,j,i), TINY_NUMBER)-er(k,j,i))/dx[2]};
          flux = 0.0;
          for (int f=0; f<6; ++f) flux -= 0.5*x[f/2]/r*d(f,k,j,i)*grad[f];
        } else if (quantity == 1) {
          const Real internal = u(IEN,k,j,i)-0.5/rho*(SQR(u(IM1,k,j,i))
              +SQR(u(IM2,k,j,i))+SQR(u(IM3,k,j,i)));
          flux = (internal+block->phydro->w(IPR,k,j,i))*vr;
        }
        sum += flux*volume/width;
      }
  const bool mass_flux = index > 0 && (index-1)%3 == 2;
  return sum*(mass_flux ? rho_unit : pressure_unit)*velocity_unit*SQR(length_unit);
}

void UpdateTaperRadiationDiagnostics(MeshBlock* block) {
  constexpr int kDiffusionHeating = 19;
  constexpr int kThermalExchange = 20;
  const AthenaArray<Real>& radiation = block->prfld->u_rad;
  const AthenaArray<Real>& diffusion = block->prfld->marshak_dface_all;
  for (int k = block->ks; k <= block->ke; ++k) {
    const Real dz = block->pcoord->dx3f(k);
    for (int j = block->js; j <= block->je; ++j) {
      const Real dy = block->pcoord->dx2f(j);
      for (int i = block->is; i <= block->ie; ++i) {
        const Real dx = block->pcoord->dx1f(i);
        const Real center = radiation(k,j,i);
        Require(std::isfinite(center) && center >= 0.0,
                "taper diagnostic requires nonnegative active radiation energy");
        Real dface[6];
        for (int face = 0; face < 6; ++face) {
          dface[face] = diffusion(face,k,j,i);
          Require(std::isfinite(dface[face]) && dface[face] >= 0.0,
                  "taper diagnostic requires nonnegative FLD diffusion coefficients");
        }
        // The implicit solve bounds finite AMR interpolation undershoots in
        // its private ghost stencil.  Reproduce that exact admissibility rule
        // here while retaining the active-cell hard check above.
        const auto bounded_ghost = [](Real value) {
          Require(std::isfinite(value),
                  "taper diagnostic requires finite radiation ghosts");
          return std::max(value, TINY_NUMBER);
        };
        const Real xm = bounded_ghost(radiation(k,j,i-1));
        const Real xp = bounded_ghost(radiation(k,j,i+1));
        const Real ym = bounded_ghost(radiation(k,j-1,i));
        const Real yp = bounded_ghost(radiation(k,j+1,i));
        const Real zm = bounded_ghost(radiation(k-1,j,i));
        const Real zp = bounded_ghost(radiation(k+1,j,i));
        block->user_out_var(kDiffusionHeating,k,j,i) =
            scf_fld_diagnostic::DiffusionHeating(
                center, xm, xp, ym, yp, zm, zp,
                dface[0], dface[1], dface[2], dface[3], dface[4], dface[5],
                dx, dy, dz);

        const Real density = block->phydro->u(IDN,k,j,i);
        const Real mx = block->phydro->u(IM1,k,j,i);
        const Real my = block->phydro->u(IM2,k,j,i);
        const Real mz = block->phydro->u(IM3,k,j,i);
        const Real gas_energy = block->phydro->u(IEN,k,j,i)
            -0.5*(mx*mx+my*my+mz*mz)/density;
#if GENERAL_EOS
        const Real temperature = block->peos->TempFromRhoEg(density, gas_energy);
#else
        const Real temperature = (gamma_gas-1.0)*gas_energy/density;
#endif
        const Real equilibrium = block->prfld->a_r*std::pow(temperature, 4);
        block->user_out_var(kThermalExchange,k,j,i) =
            block->prfld->c_ph*block->prfld->sigma_p(k,j,i)
            *scf_fld_diagnostic::ResolvableThermalDifference(
                equilibrium, center);
      }
    }
  }
}

Real HistoryRadiationEnergy(MeshBlock* block, int) {
  Real total = 0.0;
  const Real scale = pressure_unit*std::pow(length_unit, 3);
  for (int k = block->ks; k <= block->ke; ++k)
    for (int j = block->js; j <= block->je; ++j)
      for (int i = block->is; i <= block->ie; ++i)
        total += block->prfld->u_rad(k,j,i)
            *block->pcoord->GetCellVolume(k,j,i)*scale;
  return total;
}

Real HistoryGasInternalEnergy(MeshBlock* block, int) {
  Real total = 0.0;
  const Real scale = pressure_unit*std::pow(length_unit, 3);
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const Real density = block->phydro->u(IDN,k,j,i);
        const Real mx = block->phydro->u(IM1,k,j,i);
        const Real my = block->phydro->u(IM2,k,j,i);
        const Real mz = block->phydro->u(IM3,k,j,i);
        const Real kinetic = 0.5*(mx*mx+my*my+mz*mz)
            /std::max(density, TINY_NUMBER);
        total += (block->phydro->u(IEN,k,j,i)-kinetic)
            *block->pcoord->GetCellVolume(k,j,i)*scale;
      }
    }
  }
  return total;
}

Real HistoryTaperRadiationDiagnostic(MeshBlock* block, int output) {
  constexpr int kDiffusionHeating = 19;
  constexpr int kThermalExchange = 20;
  const int diagnostic = output-kTaperRadiationHistoryStart;
  // HistoryOutput visits user fields in ascending order for each MeshBlock.
  // Unlike regular data outputs it does not call UserWorkBeforeOutput, so the
  // first taper field refreshes the two cell diagnostics exactly once and the
  // remaining seven fields consume that same snapshot.
  if (diagnostic == 0) UpdateTaperRadiationDiagnostics(block);
  const Real energy_scale = pressure_unit*std::pow(length_unit, 3);
  const Real power_scale = energy_scale/time_unit;
  Real total = (diagnostic == 7 || diagnostic == 8)
      ? std::numeric_limits<Real>::infinity() : 0.0;
  int minimum_i = -1, minimum_j = -1, minimum_k = -1;
  Real minimum_ellipsoidal_radius = 0.0;
  for (int k = block->ks; k <= block->ke; ++k) {
    const Real z = block->pcoord->x3v(k);
    for (int j = block->js; j <= block->je; ++j) {
      const Real y = block->pcoord->x2v(j);
      for (int i = block->is; i <= block->ie; ++i) {
        const Real x = block->pcoord->x1v(i);
        const Real cylindrical_radius = std::hypot(x,y);
        const Real ellipsoidal_radius = std::sqrt(
            SQR(cylindrical_radius*length_unit/surface_match_equatorial_radius)
            +SQR(z*length_unit/surface_match_polar_radius));
        const Real density = block->phydro->u(IDN,k,j,i);
        const Real stellar_density = block->pscalars->s(0,k,j,i);
        if (!(density > 0.0) || stellar_density/density <= 0.5
            || ellipsoidal_radius <= 1.0) continue;
        const Real volume = block->pcoord->GetCellVolume(k,j,i);
        const Real mx = block->phydro->u(IM1,k,j,i);
        const Real my = block->phydro->u(IM2,k,j,i);
        const Real mz = block->phydro->u(IM3,k,j,i);
        const Real kinetic = 0.5*(mx*mx+my*my+mz*mz)/density;
        const Real gas_energy = std::max(
            block->phydro->u(IEN,k,j,i)-kinetic, TINY_NUMBER);
        const Real radiation_energy = std::max(
            block->prfld->u_rad(k,j,i), TINY_NUMBER);
        const Real diffusion_heating =
            block->user_out_var(kDiffusionHeating,k,j,i);
        const Real thermal_exchange =
            block->user_out_var(kThermalExchange,k,j,i);
        if (diagnostic == 0) total += stellar_density*volume*mass_unit;
        if (diagnostic == 1) total += radiation_energy*volume*energy_scale;
        if (diagnostic == 2) total += gas_energy*volume*energy_scale;
        if (diagnostic == 3) {
          total += diffusion_heating*volume*power_scale;
        }
        if (diagnostic == 4) {
          total += std::abs(diffusion_heating)*volume*power_scale;
        }
        if (diagnostic == 5) {
          total += thermal_exchange*volume*power_scale;
        }
        if (diagnostic == 6) {
          total += std::abs(thermal_exchange)*volume*power_scale;
        }
        const Real total_energy = gas_energy+radiation_energy;
        if (diagnostic == 7 && std::abs(diffusion_heating) > 0.0) {
          total = std::min(total,
              total_energy/std::abs(diffusion_heating)*time_unit);
        }
        if (diagnostic == 8 && std::abs(thermal_exchange) > 0.0) {
          const Real exchange_time =
              total_energy/std::abs(thermal_exchange)*time_unit;
          if (exchange_time < total) {
            total = exchange_time;
            minimum_i = i;
            minimum_j = j;
            minimum_k = k;
            minimum_ellipsoidal_radius = ellipsoidal_radius;
          }
        }
      }
    }
  }
  if (diagnostic == 8 && taper_exchange_diagnostic_time_threshold > 0.0
      && total <= taper_exchange_diagnostic_time_threshold
      && minimum_i >= 0) {
    const int i = minimum_i;
    const int j = minimum_j;
    const int k = minimum_k;
    const Real density = block->phydro->u(IDN,k,j,i);
    const Real stellar_density = block->pscalars->s(0,k,j,i);
    const Real mx = block->phydro->u(IM1,k,j,i);
    const Real my = block->phydro->u(IM2,k,j,i);
    const Real mz = block->phydro->u(IM3,k,j,i);
    const Real gas_energy = block->phydro->u(IEN,k,j,i)
        -0.5*(mx*mx+my*my+mz*mz)/density;
    const Real radiation_energy = block->prfld->u_rad(k,j,i);
#if GENERAL_EOS
    const Real temperature = block->peos->TempFromRhoEg(
        density, gas_energy)*temperature_unit;
#else
    const Real temperature = (gamma_gas-1.0)*gas_energy/density
        *temperature_unit;
#endif
    const Real radiation_temperature = std::pow(
        radiation_energy*pressure_unit/scf_map::kRadiationConstantCgs, 0.25);
    const Real equilibrium = block->prfld->a_r
        *std::pow(temperature/temperature_unit, 4);
    const Real thermal_exchange =
        block->user_out_var(kThermalExchange,k,j,i);
    const Real volume = block->pcoord->GetCellVolume(k,j,i);
    const Real effective_planck_opacity = block->prfld->sigma_p(k,j,i)
        /(density*rho_unit*length_unit);
    std::stringstream message;
    message << std::scientific << std::setprecision(16)
            << "[SCF_TAPER_EXCHANGE_CELL] rank=" << Globals::my_rank
            << " cycle=" << block->pmy_mesh->ncycle
            << " time=" << block->pmy_mesh->time
            << " gid=" << block->gid
            << " level=" << block->loc.level
            << " i=" << i << " j=" << j << " k=" << k
            << " x_code=" << block->pcoord->x1v(i)
            << " y_code=" << block->pcoord->x2v(j)
            << " z_code=" << block->pcoord->x3v(k)
            << " ellipsoidal_radius=" << minimum_ellipsoidal_radius
            << " rho_cgs=" << density*rho_unit
            << " stellar_rho_cgs=" << stellar_density*rho_unit
            << " stellar_fraction=" << stellar_density/density
            << " pressure_cgs=" << block->phydro->w(IPR,k,j,i)*pressure_unit
            << " gas_energy_erg_cm3=" << gas_energy*pressure_unit
            << " radiation_energy_erg_cm3=" << radiation_energy*pressure_unit
            << " gas_temperature_k=" << temperature
            << " radiation_temperature_k=" << radiation_temperature
            << " equilibrium_to_radiation="
            << equilibrium/std::max(radiation_energy, TINY_NUMBER)
            << " sigma_planck_code=" << block->prfld->sigma_p(k,j,i)
            << " effective_planck_opacity_cm2_g=" << effective_planck_opacity
            << " exchange_erg_cm3_s="
            << thermal_exchange*pressure_unit/time_unit
            << " cell_exchange_power_erg_s="
            << thermal_exchange*volume*power_scale
            << " exchange_time_s=" << total
            << std::endl;
    std::cout << message.str();
  }
  return total;
}
#endif

Real HistoryGravityDiagnostic(MeshBlock* block, int output) {
  if (output == 4) UpdateGravityDiagnostics(block);
  Real total = 0.0;
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const Real volume = block->pcoord->GetCellVolume(k,j,i);
        const Real stellar_density = block->pscalars->s(0,k,j,i);
        const Real density = block->phydro->u(IDN,k,j,i);
        if (output == 4) total += stellar_density
            *SQR(block->user_out_var(6,k,j,i))*volume;
        if (output == 5) total += stellar_density
            *SQR(block->user_out_var(5,k,j,i))*volume;
        if (output == 6) total += stellar_density
            *SQR(block->user_out_var(7,k,j,i))*volume;
        if (output == 7) total += stellar_density
            *SQR(block->user_out_var(8,k,j,i))*volume;
        if (output == 8) total += block->user_out_var(11,k,j,i)*volume;
        if (output == 9) total += block->user_out_var(12,k,j,i)*volume;
        if (output == 10) total += (density-stellar_density)*volume
            *rho_unit*std::pow(length_unit,3);
        if (output == 11 && stellar_density/density > 0.999
            && block->user_out_var(8,k,j,i) > 0.0) {
          total = std::max(total, block->user_out_var(7,k,j,i)
                                    /block->user_out_var(8,k,j,i));
        }
        if (output == 12) total += stellar_density
            *block->user_out_var(4,k,j,i)*volume;
        if (output == 13) total += 0.5*stellar_density
            *block->user_out_var(3,k,j,i)*volume;
#if NRMGFLD_ENABLED
        if (output == kBaseHistoryCount+2) total += stellar_density
            *SQR(block->user_out_var(17,k,j,i))*volume;
        if (output == kBaseHistoryCount+3) total += stellar_density
            *SQR(block->user_out_var(18,k,j,i))*volume;
        if (output == kBaseHistoryCount+4 && stellar_density/density > 0.999
            && block->user_out_var(18,k,j,i) > 0.0) {
          total = std::max(total, block->user_out_var(17,k,j,i)
                                    /block->user_out_var(18,k,j,i));
        }
        const Real x = block->pcoord->x1v(i);
        const Real y = block->pcoord->x2v(j);
        const Real z = block->pcoord->x3v(k);
        const bool in_core_region = x*x+y*y+z*z
            <= SQR(1.5*core_support_radius_code);
        if (in_core_region && output == kCoreForceHistoryStart) {
          total += stellar_density
              *SQR(block->user_out_var(17,k,j,i))*volume;
        }
        if (in_core_region && output == kCoreForceHistoryStart+1) {
          total += stellar_density
              *SQR(block->user_out_var(18,k,j,i))*volume;
        }
#endif
      }
    }
  }
  if (output == 8) {
    return total*pressure_unit*std::pow(length_unit,3)/time_unit;
  }
  if (output == 9) {
    return total*pressure_unit*std::pow(length_unit,3);
  }
  if (output == 12 || output == 13) {
    return total*pressure_unit*std::pow(length_unit,3);
  }
  return total;
}

Real HistoryRelaxationDiagnostic(MeshBlock* block, int output) {
  Real total = 0.0;
  const Real mass_scale = rho_unit*std::pow(length_unit,3);
  const Real momentum_scale = mass_scale*velocity_unit;
  const Real energy_scale = pressure_unit*std::pow(length_unit,3);
  const Real radius_scale = length_unit;
  for (int k = block->ks; k <= block->ke; ++k) {
    const Real z = block->pcoord->x3v(k);
    for (int j = block->js; j <= block->je; ++j) {
      const Real y = block->pcoord->x2v(j);
      for (int i = block->is; i <= block->ie; ++i) {
        const Real x = block->pcoord->x1v(i);
        const Real radius = std::sqrt(x*x+y*y+z*z);
        const Real cylindrical_radius = std::hypot(x,y);
        const Real volume = block->pcoord->GetCellVolume(k,j,i);
        const Real density = block->phydro->u(IDN,k,j,i);
        const Real stellar_density = block->pscalars->s(0,k,j,i);
        const Real vx = block->phydro->u(IM1,k,j,i)/density;
        const Real vy = block->phydro->u(IM2,k,j,i)/density;
        const Real vz = block->phydro->u(IM3,k,j,i)/density;
        const Real radial_velocity = radius > 0.0
            ? (x*vx+y*vy+z*vz)/radius : 0.0;
        const Real target_vx = -angular_velocity_code*y;
        const Real target_vy = angular_velocity_code*x;
        const Real dvx = vx-target_vx;
        const Real dvy = vy-target_vy;
        const Real dvz = vz;
        const Real perturbation_speed2 = dvx*dvx+dvy*dvy+dvz*dvz;
        const Real pressure = block->phydro->w(IPR,k,j,i);
        const Real sound_speed2 = AdiabaticSoundSpeedSquared(
            block, density, pressure);
        const Real stellar_fraction = std::min(
            static_cast<Real>(1.0), std::max(static_cast<Real>(0.0),
            stellar_density/density));
        const Real ellipsoidal_radius = std::sqrt(
            SQR(cylindrical_radius*length_unit/atmosphere_reference_radius)
            +SQR(z*length_unit/surface_polar_radius));

        if (output == 14) total += stellar_density*radial_velocity*volume;
        if (output == 15) total += 0.5*stellar_density
            *radial_velocity*radial_velocity*volume;
        if (output == 16) total += 0.5*stellar_density*std::max(
            static_cast<Real>(0.0), perturbation_speed2
                                      -radial_velocity*radial_velocity)*volume;
        if (output == 17 && sound_speed2 > 0.0) total += stellar_density
            *radial_velocity*radial_velocity/sound_speed2*volume;
        if (output == 18 && sound_speed2 > 0.0 && stellar_fraction > 0.5) {
          total = std::max(total, std::abs(radial_velocity)/std::sqrt(sound_speed2));
        }
        if (output == 19) total += stellar_density*radius*volume;
        if (output == 20) total += stellar_density*radius*radius*volume;
        if (output == 21) total += 3.0*pressure*stellar_fraction*volume;
        if (output == 22 || output == 23) {
          Real ax = 0.0, ay = 0.0, az = 0.0;
          if (output == 22) {
            ax = -(block->pgrav->phi(k,j,i+1)-block->pgrav->phi(k,j,i-1))
                /(block->pcoord->x1v(i+1)-block->pcoord->x1v(i-1));
            ay = -(block->pgrav->phi(k,j+1,i)-block->pgrav->phi(k,j-1,i))
                /(block->pcoord->x2v(j+1)-block->pcoord->x2v(j-1));
            az = -(block->pgrav->phi(k+1,j,i)-block->pgrav->phi(k-1,j,i))
                /(block->pcoord->x3v(k+1)-block->pcoord->x3v(k-1));
          } else {
            CoreAccelerationCode(block->pcoord, k, j, i, &ax, &ay, &az);
          }
          total += stellar_density*(x*ax+y*ay+z*az)*volume;
        }
        if (output == 24) total += 0.5*stellar_density
            *(vx*vx+vy*vy+vz*vz)*volume;
        if (output == 25) total += 0.5*stellar_density
            *perturbation_speed2*volume;
        if (output == 26 && ellipsoidal_radius > 1.0) {
          total += stellar_density*volume;
        }
        if (output == 27) total += stellar_density*ellipsoidal_radius*volume;
        if (output == 28 && stellar_fraction > 0.5) {
          total = std::max(total, ellipsoidal_radius);
        }
      }
    }
  }
  if (output == 14) return total*momentum_scale;
  if (output >= 15 && output <= 16) return total*energy_scale;
  if (output == 17 || output == 26) return total*mass_scale;
  if (output == 19) return total*mass_scale*radius_scale;
  if (output == 20) return total*mass_scale*radius_scale*radius_scale;
  if (output >= 21 && output <= 25) return total*energy_scale;
  if (output == 27) return total*mass_scale;
  return total;
}

Real HistorySurfaceMachDiagnostic(MeshBlock* block, int output) {
  const int diagnostic = output-kSurfaceMachHistoryStart;
  Real total = 0.0;
  Real max_x = 0.0, max_y = 0.0, max_z = 0.0;
  Real max_density = 0.0, max_stellar_density = 0.0, max_pressure = 0.0;
  Real max_radial_velocity = 0.0, max_sound_speed = 0.0;
  Real max_ellipsoidal_radius = 0.0;
  int max_i = 0, max_j = 0, max_k = 0;
  Real minimum_pressure_ratio = std::numeric_limits<Real>::infinity();
  Real minimum_pressure_x = 0.0, minimum_pressure_y = 0.0;
  Real minimum_pressure_z = 0.0, minimum_pressure_density = 0.0;
  Real minimum_pressure_stellar_density = 0.0;
  Real minimum_gas_pressure = 0.0, minimum_radiation_pressure = 0.0;
  Real minimum_total_pressure = 0.0, minimum_source_density = 0.0;
  Real minimum_source_pressure = 0.0, minimum_pressure_ellipsoid = 0.0;
  for (int k = block->ks; k <= block->ke; ++k) {
    const Real z = block->pcoord->x3v(k);
    for (int j = block->js; j <= block->je; ++j) {
      const Real y = block->pcoord->x2v(j);
      for (int i = block->is; i <= block->ie; ++i) {
        const Real x = block->pcoord->x1v(i);
        const Real radius = std::sqrt(x*x+y*y+z*z);
        const Real cylindrical_radius = std::hypot(x,y);
        const Real density = block->phydro->u(IDN,k,j,i);
        const Real stellar_density = block->pscalars->s(0,k,j,i);
        if (!(density > 0.0) || stellar_density/density <= 0.5) continue;
        const Real pressure = block->phydro->w(IPR,k,j,i);
        Real radiation_pressure = 0.0;
#if NRMGFLD_ENABLED
        radiation_pressure = block->prfld->u_rad(k,j,i)/3.0;
#endif
        const Real total_pressure = pressure+radiation_pressure;
        const Real sound_speed2 = AdiabaticSoundSpeedSquared(
            block, density, pressure);
        if (!(sound_speed2 > 0.0)) continue;
        const Real vx = block->phydro->u(IM1,k,j,i)/density;
        const Real vy = block->phydro->u(IM2,k,j,i)/density;
        const Real vz = block->phydro->u(IM3,k,j,i)/density;
        const Real radial_velocity = radius > 0.0
            ? (x*vx+y*vy+z*vz)/radius : 0.0;
        const Real mach = std::abs(radial_velocity)/std::sqrt(sound_speed2);
        const Real volume = block->pcoord->GetCellVolume(k,j,i);
        const Real match_ellipsoidal_radius = std::sqrt(
            SQR(cylindrical_radius*length_unit/surface_match_equatorial_radius)
            +SQR(z*length_unit/surface_match_polar_radius));
        if (diagnostic == 3
            && surface_pressure_ratio_diagnostic_threshold > 0.0
            && match_ellipsoidal_radius > 1.0) {
          const scf_map::State source = profile.Interpolate(
              cylindrical_radius*length_unit, z*length_unit);
          if (source.density > 5.0*atmosphere_density
              && source.density < surface_density_code*rho_unit
              && source.pressure > 0.0) {
            const Real ratio = total_pressure*pressure_unit/source.pressure;
            if (ratio < minimum_pressure_ratio) {
              minimum_pressure_ratio = ratio;
              minimum_pressure_x = x;
              minimum_pressure_y = y;
              minimum_pressure_z = z;
              minimum_pressure_density = density;
              minimum_pressure_stellar_density = stellar_density;
              minimum_gas_pressure = pressure;
              minimum_radiation_pressure = radiation_pressure;
              minimum_total_pressure = total_pressure;
              minimum_source_density = source.density;
              minimum_source_pressure = source.pressure;
              minimum_pressure_ellipsoid = match_ellipsoidal_radius;
            }
          }
        }
        if (diagnostic == 0 && match_ellipsoidal_radius <= 1.0) {
          total = std::max(total, mach);
        }
        if (diagnostic == 1 && match_ellipsoidal_radius > 1.0) {
          total = std::max(total, mach);
        }
        if (diagnostic == 2 && stellar_density >= surface_density_code) {
          total = std::max(total, mach);
        }
        if (diagnostic == 3 && stellar_density < surface_density_code) {
          if (mach > total) {
            total = mach;
            max_x = x;
            max_y = y;
            max_z = z;
            max_density = density;
            max_stellar_density = stellar_density;
            max_pressure = pressure;
            max_radial_velocity = radial_velocity;
            max_sound_speed = std::sqrt(sound_speed2);
            max_ellipsoidal_radius = match_ellipsoidal_radius;
            max_i = i;
            max_j = j;
            max_k = k;
          }
        }
        if (mach > 0.1) {
          if (diagnostic == 4) total += stellar_density*volume;
          if (diagnostic == 5) total += stellar_density*radius*volume;
          if (diagnostic == 6) {
            const Real density_cgs = std::max(
                stellar_density*rho_unit, std::numeric_limits<Real>::min());
            total += stellar_density*std::log(density_cgs)*volume;
          }
        }
        if (diagnostic == 7 && mach > 0.3) {
          total += stellar_density*volume;
        }
      }
    }
  }
  if (diagnostic == 4 || diagnostic == 6 || diagnostic == 7) {
    return total*mass_unit;
  }
  if (diagnostic == 5) return total*mass_unit*length_unit;
  if (diagnostic == 3
      && surface_pressure_ratio_diagnostic_threshold > 0.0
      && minimum_pressure_ratio <= surface_pressure_ratio_diagnostic_threshold) {
    std::stringstream message;
    message << std::scientific << std::setprecision(16)
            << "[SCF_SURFACE_PRESSURE_CELL] rank=" << Globals::my_rank
            << " cycle=" << block->pmy_mesh->ncycle
            << " time=" << block->pmy_mesh->time
            << " gid=" << block->gid
            << " level=" << block->loc.level
            << " x_code=" << minimum_pressure_x
            << " y_code=" << minimum_pressure_y
            << " z_code=" << minimum_pressure_z
            << " ellipsoidal_radius=" << minimum_pressure_ellipsoid
            << " rho_cgs=" << minimum_pressure_density*rho_unit
            << " stellar_rho_cgs="
            << minimum_pressure_stellar_density*rho_unit
            << " gas_pressure_cgs=" << minimum_gas_pressure*pressure_unit
            << " radiation_pressure_cgs="
            << minimum_radiation_pressure*pressure_unit
            << " total_pressure_cgs=" << minimum_total_pressure*pressure_unit
            << " source_rho_cgs=" << minimum_source_density
            << " source_pressure_cgs=" << minimum_source_pressure
            << " current_to_source_rho="
            << minimum_pressure_density*rho_unit/minimum_source_density
            << " current_to_source_gas_pressure="
            << minimum_gas_pressure*pressure_unit/minimum_source_pressure
            << " current_to_source_total_pressure=" << minimum_pressure_ratio
            << std::endl;
    std::cout << message.str();
  }
  if (diagnostic == 3 && surface_mach_diagnostic_threshold > 0.0
      && total >= surface_mach_diagnostic_threshold) {
#if NRMGFLD_ENABLED
    // The optional surface-cell report is used to distinguish a mechanical
    // surface mismatch from radiative cooling/heating at the same cell.
    // Refresh the lagged FLD terms here because surface histories precede the
    // aggregate taper histories in the output ordering.
    UpdateGravityDiagnostics(block);
    UpdateTaperRadiationDiagnostics(block);
    const Real diffusion_heating = block->user_out_var(19,max_k,max_j,max_i);
    const Real thermal_exchange = block->user_out_var(20,max_k,max_j,max_i);
    const Real density = block->phydro->u(IDN,max_k,max_j,max_i);
    const Real mx = block->phydro->u(IM1,max_k,max_j,max_i);
    const Real my = block->phydro->u(IM2,max_k,max_j,max_i);
    const Real mz = block->phydro->u(IM3,max_k,max_j,max_i);
    const Real gas_energy = block->phydro->u(IEN,max_k,max_j,max_i)
        -0.5*(mx*mx+my*my+mz*mz)/density;
    const Real radiation_energy = block->prfld->u_rad(max_k,max_j,max_i);
    const Real radiation_pressure = radiation_energy/3.0;
    const Real total_pressure = max_pressure+radiation_pressure;
    const Real local_energy = gas_energy+radiation_energy;
    const Real diffusion_time = std::abs(diffusion_heating) > 0.0
        ? local_energy/std::abs(diffusion_heating)*time_unit
        : std::numeric_limits<Real>::infinity();
    const Real exchange_time = std::abs(thermal_exchange) > 0.0
        ? local_energy/std::abs(thermal_exchange)*time_unit
        : std::numeric_limits<Real>::infinity();
    const Real acceleration_scale = velocity_unit*velocity_unit/length_unit;
    const Real pressure_acceleration =
        block->user_out_var(9,max_k,max_j,max_i)*acceleration_scale;
    const Real gravity_acceleration =
        block->user_out_var(10,max_k,max_j,max_i)*acceleration_scale;
    const Real radiation_acceleration =
        block->user_out_var(16,max_k,max_j,max_i)*acceleration_scale;
    const Real full_force_residual =
        block->user_out_var(17,max_k,max_j,max_i)*acceleration_scale;
    const Real full_force_scale =
        block->user_out_var(18,max_k,max_j,max_i)*acceleration_scale;
    const Real radius = std::sqrt(max_x*max_x+max_y*max_y+max_z*max_z);
    const Real dpx = (block->phydro->w(IPR,max_k,max_j,max_i+1)
                     -block->phydro->w(IPR,max_k,max_j,max_i-1))
        /(block->pcoord->x1v(max_i+1)-block->pcoord->x1v(max_i-1));
    const Real dpy = (block->phydro->w(IPR,max_k,max_j+1,max_i)
                     -block->phydro->w(IPR,max_k,max_j-1,max_i))
        /(block->pcoord->x2v(max_j+1)-block->pcoord->x2v(max_j-1));
    const Real dpz = (block->phydro->w(IPR,max_k+1,max_j,max_i)
                     -block->phydro->w(IPR,max_k-1,max_j,max_i))
        /(block->pcoord->x3v(max_k+1)-block->pcoord->x3v(max_k-1));
    const Real apx = -dpx/density;
    const Real apy = -dpy/density;
    const Real apz = -dpz/density;
    const Real asx = -(block->pgrav->phi(max_k,max_j,max_i+1)
                      -block->pgrav->phi(max_k,max_j,max_i-1))
        /(block->pcoord->x1v(max_i+1)-block->pcoord->x1v(max_i-1));
    const Real asy = -(block->pgrav->phi(max_k,max_j+1,max_i)
                      -block->pgrav->phi(max_k,max_j-1,max_i))
        /(block->pcoord->x2v(max_j+1)-block->pcoord->x2v(max_j-1));
    const Real asz = -(block->pgrav->phi(max_k+1,max_j,max_i)
                      -block->pgrav->phi(max_k-1,max_j,max_i))
        /(block->pcoord->x3v(max_k+1)-block->pcoord->x3v(max_k-1));
    Real acx, acy, acz;
    CoreAccelerationCode(block->pcoord, max_k, max_j, max_i,
                         &acx, &acy, &acz);
    Real arx = 0.0, ary = 0.0, arz = 0.0;
    block->prfld->RadiationAcceleration(
        max_k, max_j, max_i, density, &arx, &ary, &arz);
    const Real centrifugal_x = angular_velocity_code*angular_velocity_code*max_x;
    const Real centrifugal_y = angular_velocity_code*angular_velocity_code*max_y;
    const Real inverse_radius = radius > 0.0 ? 1.0/radius : 0.0;
    const auto radial_projection = [=](Real ax, Real ay, Real az) {
      return (max_x*ax+max_y*ay+max_z*az)*inverse_radius*acceleration_scale;
    };
    const Real pressure_acceleration_radial = radial_projection(apx, apy, apz);
    const Real gravity_acceleration_radial = radial_projection(
        asx+acx, asy+acy, asz+acz);
    const Real radiation_acceleration_radial = radial_projection(arx, ary, arz);
    const Real centrifugal_acceleration_radial = radial_projection(
        centrifugal_x, centrifugal_y, 0.0);
    const Real full_force_residual_radial = radial_projection(
        apx+asx+acx+arx+centrifugal_x,
        apy+asy+acy+ary+centrifugal_y, apz+asz+acz+arz);
    const scf_map::State source = profile.Interpolate(
        std::hypot(max_x,max_y)*length_unit, max_z*length_unit);
#endif
    std::stringstream message;
    message << std::scientific << std::setprecision(16)
            << "[SCF_SURFACE_MACH_CELL] rank=" << Globals::my_rank
            << " cycle=" << block->pmy_mesh->ncycle
            << " time=" << block->pmy_mesh->time
            << " gid=" << block->gid
            << " level=" << block->loc.level
            << " i=" << max_i << " j=" << max_j << " k=" << max_k
            << " x_code=" << max_x
            << " y_code=" << max_y
            << " z_code=" << max_z
            << " rho_code=" << max_density
            << " stellar_rho_code=" << max_stellar_density
            << " pressure_code=" << max_pressure
            << " vr_code=" << max_radial_velocity
            << " cs_code=" << max_sound_speed
            << " mach=" << total
            << " ellipsoidal_radius=" << max_ellipsoidal_radius
            << " rho_cgs=" << max_density*rho_unit
            << " stellar_rho_cgs=" << max_stellar_density*rho_unit
            << " pressure_cgs=" << max_pressure*pressure_unit
            << " vr_cgs=" << max_radial_velocity*velocity_unit
            << " cs_cgs=" << max_sound_speed*velocity_unit
#if NRMGFLD_ENABLED
            << " fld_diffusion_erg_cm3_s="
            << diffusion_heating*pressure_unit/time_unit
            << " fld_exchange_erg_cm3_s="
            << thermal_exchange*pressure_unit/time_unit
            << " fld_diffusion_time_s=" << diffusion_time
            << " fld_exchange_time_s=" << exchange_time
            << " pressure_accel_cgs=" << pressure_acceleration
            << " gravity_accel_cgs=" << gravity_acceleration
            << " radiation_accel_cgs=" << radiation_acceleration
            << " full_force_residual_cgs=" << full_force_residual
            << " full_force_relative="
            << full_force_residual/std::max(full_force_scale, TINY_NUMBER)
            << " pressure_accel_radial_cgs=" << pressure_acceleration_radial
            << " gravity_accel_radial_cgs=" << gravity_acceleration_radial
            << " radiation_accel_radial_cgs=" << radiation_acceleration_radial
            << " centrifugal_accel_radial_cgs="
            << centrifugal_acceleration_radial
            << " full_force_residual_radial_cgs="
            << full_force_residual_radial
            << " source_rho_cgs=" << source.density
            << " source_pressure_cgs=" << source.pressure
            << " current_to_source_rho="
            << max_density*rho_unit/std::max(source.density,
                                             std::numeric_limits<Real>::min())
            << " radiation_pressure_cgs="
            << radiation_pressure*pressure_unit
            << " total_pressure_cgs=" << total_pressure*pressure_unit
            << " current_to_source_gas_pressure="
            << max_pressure*pressure_unit/std::max(
                source.pressure, std::numeric_limits<Real>::min())
            << " current_to_source_total_pressure="
            << total_pressure*pressure_unit/std::max(
                source.pressure, std::numeric_limits<Real>::min())
#endif
            << std::endl;
    std::cout << message.str();
  }
  return total;
}

#if EOS_TABLE_ENABLED
Real HistoryEosTableMargin(MeshBlock* block, int output) {
  const int diagnostic = output-kEosTableHistoryStart;
  EosTable *table = block->peos->ptable;
  Require(table != nullptr && table->nVar > 3,
          "EOS table margin diagnostic requires a temperature field");
  Real minimum_margin = std::numeric_limits<Real>::infinity();
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const Real density = block->phydro->u(IDN,k,j,i);
        const Real mx = block->phydro->u(IM1,k,j,i);
        const Real my = block->phydro->u(IM2,k,j,i);
        const Real mz = block->phydro->u(IM3,k,j,i);
        const Real kinetic = 0.5*(mx*mx+my*my+mz*mz)
            /std::max(density, TINY_NUMBER);
        const Real gas_energy = block->phydro->u(IEN,k,j,i)-kinetic;
        if (!(density > 0.0) || !(gas_energy > 0.0)
            || !std::isfinite(density) || !std::isfinite(gas_energy)) {
          return -std::numeric_limits<Real>::infinity();
        }
        const Real x1 = std::log10(density*table->rhoUnit);
        // The temperature field uses the gas-energy table coordinate.  Its
        // EosRatios entry is index 3 in the standard Athena EOS table layout.
        const Real x2 = std::log10(gas_energy*table->EosRatios(3)*table->eUnit)
            +eos_dens_pow*x1;
        Real margin = 0.0;
        if (diagnostic == 0) margin = x1-table->logRhoMin;
        if (diagnostic == 1) margin = table->logRhoMax-x1;
        if (diagnostic == 2) margin = x2-table->logEgasMin;
        if (diagnostic == 3) margin = table->logEgasMax-x2;
        minimum_margin = std::min(minimum_margin, margin);
      }
    }
  }
  return minimum_margin;
}
#endif

Real HistoryRelaxationDamping(MeshBlock* block, int output) {
  const int local_output = output-kRelaxationHistoryStart;
  const Real value = block->ruser_meshblock_data[0](local_output);
  const Real energy_scale = pressure_unit*std::pow(length_unit, 3);
  return local_output % 2 == 0
      ? value*energy_scale : value*energy_scale/time_unit;
}
}  // namespace

void Mesh::InitUserMeshData(ParameterInput* pin) {
  root_logical_level = root_level;
  Require(mesh_size.nx2 > 1 && mesh_size.nx3 > 1,
          "a three-dimensional Cartesian mesh is required");
  const std::string frame = pin->GetOrAddString("problem", "frame", "inertial");
  Require(frame == "inertial",
          "only problem/frame=inertial is implemented");
  const std::string filename = pin->GetString("problem", "scf_profile_file");
  rho_unit = pin->GetReal("hydro", "rho_unit");
  pressure_unit = pin->GetReal("hydro", "egas_unit");
  length_unit = pin->GetReal("hydro", "leng_unit");
  gamma_gas = pin->GetReal("hydro", "gamma");
#if EOS_TABLE_ENABLED
  eos_dens_pow = pin->GetOrAddReal("hydro", "dens_pow", -1.0);
#endif
  mean_molecular_weight = pin->GetReal("hydro", "mu");
#if GENERAL_EOS
  temperature_unit = pin->GetReal("hydro", "T_unit");
#else
  temperature_unit = 1.0;
#endif
  lte_temperature_min = pin->GetOrAddReal(
      "problem", "lte_temperature_min_k", 1.0e2);
  lte_temperature_max = pin->GetOrAddReal(
      "problem", "lte_temperature_max_k", 1.0e9);
  angular_velocity = pin->GetReal("problem", "angular_velocity_rad_s");
  relaxation_velocity_tau = pin->GetOrAddReal(
      "problem", "relaxation_velocity_tau", -1.0);
  relaxation_taper_start = pin->GetOrAddReal(
      "problem", "relaxation_taper_start", -1.0);
  relaxation_taper_end = pin->GetOrAddReal(
      "problem", "relaxation_taper_end", -1.0);
  relaxation_core_radius = pin->GetOrAddReal(
      "problem", "relaxation_core_radius_cm", -1.0);
  relaxation_core_taper_width = pin->GetOrAddReal(
      "problem", "relaxation_core_taper_width_cm", 0.0);
  relaxation_core_strength = pin->GetOrAddReal(
      "problem", "relaxation_core_strength", 1.0);
  relaxation_core_tau = pin->GetOrAddReal(
      "problem", "relaxation_core_tau", relaxation_velocity_tau);
  atmosphere_density = pin->GetReal("problem", "atmosphere_density_g_cm3");
  const Real atmosphere_temperature =
      pin->GetReal("problem", "atmosphere_temperature_k");
  const std::string atmosphere_mode = pin->GetOrAddString(
      "problem", "atmosphere_mode", "isothermal_monopole");
  isothermal_atmosphere = atmosphere_mode == "isothermal_monopole";
  Require(isothermal_atmosphere || atmosphere_mode == "uniform",
          "atmosphere_mode must be isothermal_monopole or uniform");
  core_mass = pin->GetReal("problem", "core_mass_g");
  core_support_radius = pin->GetReal("problem", "core_support_radius_cm");
  luminosity_ramp_start = pin->GetOrAddReal(
      "problem", "luminosity_ramp_start", 0.0);
  luminosity_ramp_duration = pin->GetOrAddReal(
      "problem", "luminosity_ramp_duration", 0.0);
  Require(std::isfinite(luminosity_ramp_start)
              && std::isfinite(luminosity_ramp_duration)
              && luminosity_ramp_start >= 0.0 && luminosity_ramp_duration >= 0.0,
          "luminosity ramp times must be finite and nonnegative (code units)");
  core_luminosity_lsun = pin->GetOrAddReal(
      "problem", "core_luminosity_lsun", 0.0);
  luminosity_heating_radius = pin->GetOrAddReal(
      "problem", "luminosity_heating_radius_cm", core_support_radius);
  rebuild_radiative_surface = pin->GetOrAddBoolean(
      "problem", "rebuild_radiative_surface", false);
  radiative_surface_match_density = pin->GetOrAddReal(
      "problem", "radiative_surface_match_density_g_cm3", 3.0e-9);
  radiative_surface_superadiabatic_peak = pin->GetOrAddReal(
      "problem", "radiative_surface_superadiabatic_peak", 0.0);
  radiative_surface_superadiabatic_width = pin->GetOrAddReal(
      "problem", "radiative_surface_superadiabatic_width_fraction", 0.1);
  const Real gas_mass = pin->GetReal("problem", "gas_mass_g");
  atmosphere_reference_radius = pin->GetReal(
      "problem", "atmosphere_reference_radius_cm");
  surface_polar_radius = pin->GetOrAddReal(
      "problem", "surface_polar_radius_cm", atmosphere_reference_radius);
  surface_match_equatorial_radius = pin->GetOrAddReal(
      "problem", "surface_match_radius_cm", atmosphere_reference_radius);
  surface_match_polar_radius = pin->GetOrAddReal(
      "problem", "surface_match_polar_radius_cm",
      surface_match_equatorial_radius);
  quadrature_order = pin->GetOrAddInteger("problem", "cell_quadrature_order", 2);
  rotate_atmosphere = pin->GetOrAddBoolean(
      "problem", "rotate_atmosphere", false);
  Require(rho_unit > 0.0 && pressure_unit > 0.0 && length_unit > 0.0,
          "hydro units must be positive");
  Require(gamma_gas > 1.0 && mean_molecular_weight > 0.0
              && temperature_unit > 0.0,
          "gamma, mean molecular weight, and temperature unit must be valid");
  Require(lte_temperature_min > 0.0
              && lte_temperature_max > lte_temperature_min,
          "LTE temperature bracket must be positive and ordered");
  Require(angular_velocity >= 0.0 && atmosphere_density > 0.0
          && atmosphere_temperature > 0.0,
          "rotation and atmosphere parameters must be nonnegative/positive");
  Require((relaxation_velocity_tau < 0.0
              && relaxation_taper_start < 0.0
              && relaxation_taper_end < 0.0)
          || (relaxation_velocity_tau > 0.0
              && relaxation_taper_start >= 0.0
              && relaxation_taper_end > relaxation_taper_start),
          "velocity relaxation must be disabled or have tau>0 and 0<=start<end");
  Require(relaxation_core_taper_width >= 0.0
              && relaxation_core_strength >= 0.0
              && relaxation_core_strength <= 1.0
              && (relaxation_core_radius < 0.0 || relaxation_core_tau > 0.0),
          "core relaxation taper, strength, and tau must be valid");
  Require(relaxation_core_radius < 0.0 || relaxation_velocity_tau > 0.0,
          "core relaxation requires positive global velocity relaxation tau");
  Require(core_mass > 0.0 && core_support_radius > 0.0 && gas_mass > 0.0
          && core_luminosity_lsun >= 0.0 && luminosity_heating_radius > 0.0
          && radiative_surface_match_density > atmosphere_density
          && radiative_surface_superadiabatic_peak >= 0.0
          && radiative_surface_superadiabatic_width > 0.0
          && atmosphere_reference_radius > 0.0 && surface_polar_radius > 0.0
          && surface_match_equatorial_radius > 0.0
          && surface_match_polar_radius > 0.0,
          "core, gas, and atmosphere reference parameters must be positive");
  Require(quadrature_order >= 1 && quadrature_order <= 3,
          "cell_quadrature_order must be 1, 2, or 3");
  const Real ideal_atmosphere_pressure = atmosphere_density
      *scf_map::kGasConstantCgs*atmosphere_temperature
      /mean_molecular_weight;
  atmosphere_pressure = pin->GetOrAddReal(
      "problem", "atmosphere_pressure_dyn_cm2", ideal_atmosphere_pressure);
  if (pin->GetOrAddBoolean("problem", "atmosphere_pressure_from_eos", false)) {
#if NRMGFLD_ENABLED && EOS_TABLE_ENABLED
    EosTable atmosphere_eos(pin);
    atmosphere_pressure = MaterialPressureFromRhoT(
        atmosphere_eos, atmosphere_density, atmosphere_temperature);
    Require(std::isfinite(atmosphere_pressure) && atmosphere_pressure > 0.0,
            "requested atmosphere density/temperature is outside material EOS");
    // Record the actual pressure, including when an old input supplied P.
    pin->SetReal("problem", "atmosphere_pressure_dyn_cm2", atmosphere_pressure);
#else
    Require(false, "atmosphere_pressure_from_eos requires tabulated NR-FLD");
#endif
  }
  atmosphere_sound_speed_squared = atmosphere_pressure/atmosphere_density;
  velocity_unit = std::sqrt(pressure_unit/rho_unit);
  time_unit = length_unit/velocity_unit;
  mass_unit = rho_unit*std::pow(length_unit,3);
  gravity_code = 6.67430e-8*rho_unit*time_unit*time_unit;
  four_pi_gravity_code = 4.0*PI*gravity_code;
  angular_velocity_code = angular_velocity*time_unit;
  core_mass_code = core_mass/mass_unit;
  core_support_radius_code = core_support_radius/length_unit;
  relaxation_core_radius_code = relaxation_core_radius/length_unit;
  relaxation_core_taper_width_code = relaxation_core_taper_width/length_unit;
  core_gm_code = gravity_code*core_mass_code;
  constexpr Real kSolarLuminosityCgs = 3.828e33;
  const Real power_unit = pressure_unit*std::pow(length_unit,3)/time_unit;
  core_luminosity_code = core_luminosity_lsun*kSolarLuminosityCgs/power_unit;
  luminosity_heating_radius_code = luminosity_heating_radius/length_unit;
  luminosity_kernel_normalization_code =
      scf_luminosity::VolumeNormalization(luminosity_heating_radius_code);
  atmosphere_monopole_gm = 6.67430e-8*(gas_mass+core_mass);
  atmosphere_density_floor = pin->GetReal("hydro", "dfloor")*rho_unit;
  atmosphere_pressure_floor = pin->GetReal("hydro", "pfloor")*pressure_unit;
  Require(atmosphere_density_floor > 0.0
          && atmosphere_density_floor <= atmosphere_density,
          "hydro density floor must be positive and no larger than atmosphere rho");
  Require(atmosphere_pressure_floor > 0.0
          && atmosphere_pressure_floor <= atmosphere_pressure,
          "hydro pressure floor must be positive and no larger than atmosphere pressure");
  atmosphere_model = {};
  atmosphere_model.density_reference = atmosphere_density;
  atmosphere_model.pressure_reference = atmosphere_pressure;
  atmosphere_model.density_floor = atmosphere_density_floor;
  atmosphere_model.pressure_floor = atmosphere_pressure_floor;
  atmosphere_model.sound_speed_squared = atmosphere_sound_speed_squared;
  atmosphere_model.reference_radius = atmosphere_reference_radius;
  atmosphere_model.monopole_gm = atmosphere_monopole_gm;
  atmosphere_model.isothermal_monopole = isothermal_atmosphere;
  atmosphere_model.rotate = rotate_atmosphere;
  profile.Load(filename, mean_molecular_weight);
#if NRMGFLD_ENABLED
  Require(pin->GetOrAddBoolean("fld", "is_couple", true),
          "FLD gas-radiation coupling must be enabled");
  Require(pin->GetOrAddBoolean("fld", "include_radiation_force", true),
          "FLD radiation force must be enabled for the pressure split");
  Require(pin->GetOrAddBoolean("fld", "use_opacity_table", true),
          "the radiation-supported model requires an opacity table");
  opacity_table = new UserOpacityTable(pin);
  if (rebuild_radiative_surface) {
#if EOS_TABLE_ENABLED
    EosTable surface_eos(pin);
    constexpr Real kSolarLuminosityCgs = 3.828e33;
    RebuildRadiativeSurfaceProfile(
        surface_eos, core_luminosity_lsun*kSolarLuminosityCgs);
#else
    Require(false, "radiative surface rebuild requires a tabulated EOS");
#endif
  }
  const Real external_temperature = pin->GetOrAddReal(
      "problem", "radiation_external_temperature", 0.0);
  Require(external_temperature >= 0.0,
          "radiation_external_temperature must be nonnegative");
  external_radiation_energy_code = scf_map::kRadiationConstantCgs
      *std::pow(external_temperature, 4)/pressure_unit;
  pointwise_fld_surface_cells = pin->GetOrAddBoolean(
      "problem", "pointwise_fld_surface_cells", false);
  planck_taper_enabled = pin->GetOrAddBoolean(
      "problem", "atmosphere_planck_taper_enabled", true);
  planck_taper_radius = pin->GetOrAddReal(
      "problem", "atmosphere_planck_taper_radius_cm",
      surface_match_equatorial_radius);
  planck_taper_polar_radius = pin->GetOrAddReal(
      "problem", "atmosphere_planck_taper_polar_radius_cm",
      planck_taper_radius);
  planck_taper_width = pin->GetOrAddReal(
      "problem", "atmosphere_planck_taper_width_cm", 0.0);
  marshak_alpha = pin->GetOrAddReal("problem", "marshak_alpha", 0.5);
  radiation_startup_dt_cap = pin->GetOrAddReal(
      "problem", "radiation_startup_dt_cap", -1.0);
  radiation_startup_dt_end = pin->GetOrAddReal(
      "problem", "radiation_startup_dt_end", 0.0);
  taper_exchange_diagnostic_time_threshold = pin->GetOrAddReal(
      "problem", "taper_exchange_diagnostic_time_threshold_s", -1.0);
  Require(planck_taper_radius > 0.0 && planck_taper_polar_radius > 0.0
              && planck_taper_width >= 0.0
              && marshak_alpha > 0.0 && radiation_startup_dt_end >= 0.0,
          "invalid Planck taper or Marshak boundary parameter");
  Require(taper_exchange_diagnostic_time_threshold != 0.0,
          "taper exchange diagnostic threshold must be negative or positive");
  if (radiation_startup_dt_cap > 0.0) {
    EnrollUserTimeStepFunction(RadiationStartupTimeStep);
  }
#endif

  SetGravitationalConstant(gravity_code);
  EnrollUserMGGravitySourceMaskFunction(AtmosphereGravityMask);
  EnrollUserExplicitSourceFunction(CoreGravitySource);
  surface_refinement_level = pin->GetOrAddInteger(
      "problem", "surface_refinement_level", 3);
  surface_tracer_lower = pin->GetOrAddReal(
      "problem", "surface_tracer_lower", 1.0e-6);
  surface_tracer_upper = pin->GetOrAddReal(
      "problem", "surface_tracer_upper", 1.0-1.0e-6);
  surface_refinement_use_tracer = pin->GetOrAddBoolean(
      "problem", "surface_refinement_use_tracer", true);
  const Real surface_density = pin->GetOrAddReal(
      "problem", "surface_refinement_density_g_cm3", 1.0e-9);
  surface_density_code = surface_density/rho_unit;
  surface_mach_diagnostic_threshold = pin->GetOrAddReal(
      "problem", "surface_mach_diagnostic_threshold", -1.0);
  surface_pressure_ratio_diagnostic_threshold = pin->GetOrAddReal(
      "problem", "surface_pressure_ratio_diagnostic_threshold", -1.0);
  Require(surface_refinement_level >= 0
              && surface_refinement_level <= max_level-root_level,
          "surface_refinement_level must lie within the configured mesh levels");
  Require(surface_tracer_lower >= 0.0
              && surface_tracer_lower < surface_tracer_upper
              && surface_tracer_upper <= 1.0,
          "invalid surface tracer refinement interval");
  Require(surface_density > 0.0,
          "surface_refinement_density_g_cm3 must be positive");
  Require(surface_pressure_ratio_diagnostic_threshold != 0.0,
          "surface pressure ratio diagnostic threshold must be negative or positive");
  if (adaptive) EnrollUserRefinementCondition(SurfaceRefinementCondition);
  const char* boundary_names[6] = {
      "ix1_bc", "ox1_bc", "ix2_bc", "ox2_bc", "ix3_bc", "ox3_bc"};
  BValFunc boundary_functions[6] = {
      InnerX1, OuterX1, InnerX2, OuterX2, InnerX3, OuterX3};
#if NRMGFLD_ENABLED
  FLDBoundaryFunc fld_boundaries[6] = {
      FLDIX1, FLDOX1, FLDIX2, FLDOX2, FLDIX3, FLDOX3};
  NRBoundaryFunc nr_boundaries[6] = {
      NRIX1, NROX1, NRIX2, NROX2, NRIX3, NROX3};
  MGBoundaryFunc linear_boundaries[6] = {
      MGIX1, MGOX1, MGIX2, MGOX2, MGIX3, MGOX3};
#endif
  for (int face = 0; face < 6; ++face) {
    Require(pin->GetString("mesh", boundary_names[face]) == "user",
            "all hydrodynamic boundaries must be user");
    Require(pin->GetString("gravity", boundary_names[face]) == "multipole",
            "all gravity boundaries must be isolated multipole");
    EnrollUserBoundaryFunction(static_cast<BoundaryFace>(face),
                               boundary_functions[face]);
#if NRMGFLD_ENABLED
    Require(pin->GetString("nrfld", boundary_names[face]) == "user"
                && pin->GetString(
                    "nrfld", std::string("linearMG_")+boundary_names[face])
                    == "user",
            "all NR-FLD and linear-MG boundaries must be user");
    const BoundaryFace boundary_face = static_cast<BoundaryFace>(face);
    EnrollUserFLDBoundaryFunction(boundary_face, fld_boundaries[face]);
    EnrollUserNRBoundaryFunction(boundary_face, nr_boundaries[face]);
    EnrollUserLinearMGBoundaryFunction(boundary_face,
                                       linear_boundaries[face]);
#endif
  }
  Require(pin->GetOrAddBoolean("gravity", "fill_ghost", true),
          "gravity/fill_ghost must be true for force diagnostics");

  AllocateUserHistoryOutput(kHistoryCount);
  EnrollUserHistoryOutput(0, HistoryMass, "mapped_mass_g");
  EnrollUserHistoryOutput(1, HistoryStellarMass, "mapped_stellar_mass_g");
  EnrollUserHistoryOutput(2, HistoryAngularMomentum, "mapped_Jz_g_cm2_s");
  EnrollUserHistoryOutput(3, HistoryTotalEnergy, "mapped_E_erg");
  EnrollUserHistoryOutput(4, HistoryGravityDiagnostic, "phi_error2");
  EnrollUserHistoryOutput(5, HistoryGravityDiagnostic, "phi_norm2");
  EnrollUserHistoryOutput(6, HistoryGravityDiagnostic, "force_error2");
  EnrollUserHistoryOutput(7, HistoryGravityDiagnostic, "force_norm2");
  EnrollUserHistoryOutput(8, HistoryGravityDiagnostic, "core_power_erg_s");
  EnrollUserHistoryOutput(9, HistoryGravityDiagnostic, "gravity_torque_erg");
  EnrollUserHistoryOutput(10, HistoryGravityDiagnostic, "atmosphere_mass_g");
  EnrollUserHistoryOutput(11, HistoryGravityDiagnostic, "force_relative_max",
                          UserHistoryOperation::max);
  EnrollUserHistoryOutput(12, HistoryGravityDiagnostic,
                          "core_potential_energy_erg");
  EnrollUserHistoryOutput(13, HistoryGravityDiagnostic,
                          "self_potential_energy_erg");
  EnrollUserHistoryOutput(14, HistoryRelaxationDiagnostic,
                          "stellar_radial_momentum_g_cm_s");
  EnrollUserHistoryOutput(15, HistoryRelaxationDiagnostic,
                          "stellar_radial_ke_erg");
  EnrollUserHistoryOutput(16, HistoryRelaxationDiagnostic,
                          "stellar_nonradial_perturbation_ke_erg");
  EnrollUserHistoryOutput(17, HistoryRelaxationDiagnostic,
                          "stellar_radial_mach2_mass_g");
  EnrollUserHistoryOutput(18, HistoryRelaxationDiagnostic,
                          "stellar_radial_mach_max", UserHistoryOperation::max);
  EnrollUserHistoryOutput(19, HistoryRelaxationDiagnostic,
                          "stellar_r_mass_g_cm");
  EnrollUserHistoryOutput(20, HistoryRelaxationDiagnostic,
                          "stellar_r2_mass_g_cm2");
  EnrollUserHistoryOutput(21, HistoryRelaxationDiagnostic,
                          "stellar_pressure_virial_erg");
  EnrollUserHistoryOutput(22, HistoryRelaxationDiagnostic,
                          "stellar_self_gravity_virial_erg");
  EnrollUserHistoryOutput(23, HistoryRelaxationDiagnostic,
                          "stellar_core_gravity_virial_erg");
  EnrollUserHistoryOutput(24, HistoryRelaxationDiagnostic,
                          "stellar_kinetic_energy_erg");
  EnrollUserHistoryOutput(25, HistoryRelaxationDiagnostic,
                          "stellar_perturbation_ke_erg");
  EnrollUserHistoryOutput(26, HistoryRelaxationDiagnostic,
                          "stellar_mass_outside_initial_surface_g");
  EnrollUserHistoryOutput(27, HistoryRelaxationDiagnostic,
                          "stellar_ellipsoidal_radius_mass_g");
  EnrollUserHistoryOutput(28, HistoryRelaxationDiagnostic,
                          "stellar_ellipsoidal_radius_max", UserHistoryOperation::max);
  EnrollUserHistoryOutput(kWenozHistoryStart, HistoryWenozCells,
                          "wenoz_available_cells");
  EnrollUserHistoryOutput(kWenozHistoryStart+1, HistoryWenozCells,
                          "wenoz_sensor_fallback_cells");
  EnrollUserHistoryOutput(kWenozHistoryStart+2, HistoryWenozCells,
                          "wenoz_amr_fallback_cells");
  EnrollUserHistoryOutput(kWenozHistoryStart+3, HistoryWenozCells,
                          "wenoz_plm_fallback_cells");
  for (int level = 0; level < kTrackedMeshLevels; ++level) {
    std::stringstream name;
    name << "wenoz_plm_fallback_cells_L" << level;
    EnrollUserHistoryOutput(kWenozLevelHistoryStart+level, HistoryWenozCells,
                            name.str().c_str());
  }
  EnrollUserHistoryOutput(kWenozFallbackMassHistory, HistoryWenozFallbackMass,
                          "wenoz_plm_fallback_stellar_mass_g");
  for (int level = 0; level < kTrackedMeshLevels; ++level) {
    std::stringstream name;
    name << "meshblocks_L" << level;
    EnrollUserHistoryOutput(kMeshBlockHistoryStart+level, HistoryMeshLevel,
                            name.str().c_str());
  }
  EnrollUserHistoryOutput(kSurfaceMachHistoryStart,
                          HistorySurfaceMachDiagnostic,
                          "stellar_radial_mach_max_interior",
                          UserHistoryOperation::max);
  EnrollUserHistoryOutput(kSurfaceMachHistoryStart+1,
                          HistorySurfaceMachDiagnostic,
                          "stellar_radial_mach_max_surface_taper",
                          UserHistoryOperation::max);
  EnrollUserHistoryOutput(kSurfaceMachHistoryStart+2,
                          HistorySurfaceMachDiagnostic,
                          "stellar_radial_mach_max_rho_ge_surface",
                          UserHistoryOperation::max);
  EnrollUserHistoryOutput(kSurfaceMachHistoryStart+3,
                          HistorySurfaceMachDiagnostic,
                          "stellar_radial_mach_max_rho_lt_surface",
                          UserHistoryOperation::max);
  EnrollUserHistoryOutput(kSurfaceMachHistoryStart+4,
                          HistorySurfaceMachDiagnostic,
                          "stellar_mass_radial_mach_gt_0p1_g");
  EnrollUserHistoryOutput(kSurfaceMachHistoryStart+5,
                          HistorySurfaceMachDiagnostic,
                          "stellar_r_mass_radial_mach_gt_0p1_g_cm");
  EnrollUserHistoryOutput(kSurfaceMachHistoryStart+6,
                          HistorySurfaceMachDiagnostic,
                          "stellar_logrho_mass_radial_mach_gt_0p1_g");
  EnrollUserHistoryOutput(kSurfaceMachHistoryStart+7,
                          HistorySurfaceMachDiagnostic,
                          "stellar_mass_radial_mach_gt_0p3_g");
#if NRMGFLD_ENABLED
  EnrollUserHistoryOutput(kBaseHistoryCount, HistoryRadiationEnergy,
                          "radiation_energy_erg");
  EnrollUserHistoryOutput(kBaseHistoryCount+1, HistoryGasInternalEnergy,
                          "gas_internal_energy_erg");
  EnrollUserHistoryOutput(kBaseHistoryCount+2, HistoryGravityDiagnostic,
                          "full_force_error2");
  EnrollUserHistoryOutput(kBaseHistoryCount+3, HistoryGravityDiagnostic,
                          "full_force_norm2");
  EnrollUserHistoryOutput(kBaseHistoryCount+4, HistoryGravityDiagnostic,
                          "full_force_relative_max",
                          UserHistoryOperation::max);
#endif
#if EOS_TABLE_ENABLED
  EnrollUserHistoryOutput(kEosTableHistoryStart, HistoryEosTableMargin,
                          "eos_logrho_lower_margin_dex",
                          UserHistoryOperation::min);
  EnrollUserHistoryOutput(kEosTableHistoryStart+1, HistoryEosTableMargin,
                          "eos_logrho_upper_margin_dex",
                          UserHistoryOperation::min);
  EnrollUserHistoryOutput(kEosTableHistoryStart+2, HistoryEosTableMargin,
                          "eos_logu_lower_margin_dex",
                          UserHistoryOperation::min);
  EnrollUserHistoryOutput(kEosTableHistoryStart+3, HistoryEosTableMargin,
                          "eos_logu_upper_margin_dex",
                          UserHistoryOperation::min);
#endif
#if NRMGFLD_ENABLED
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart,
                          HistoryTaperRadiationDiagnostic,
                          "taper_stellar_mass_g");
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart+1,
                          HistoryTaperRadiationDiagnostic,
                          "taper_radiation_energy_erg");
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart+2,
                          HistoryTaperRadiationDiagnostic,
                          "taper_gas_internal_energy_erg");
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart+3,
                          HistoryTaperRadiationDiagnostic,
                          "taper_diffusion_power_erg_s");
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart+4,
                          HistoryTaperRadiationDiagnostic,
                          "taper_abs_diffusion_power_erg_s");
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart+5,
                          HistoryTaperRadiationDiagnostic,
                          "taper_exchange_power_erg_s");
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart+6,
                          HistoryTaperRadiationDiagnostic,
                          "taper_abs_exchange_power_erg_s");
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart+7,
                          HistoryTaperRadiationDiagnostic,
                          "taper_diffusion_time_min_s",
                          UserHistoryOperation::min);
  EnrollUserHistoryOutput(kTaperRadiationHistoryStart+8,
                          HistoryTaperRadiationDiagnostic,
                          "taper_exchange_time_min_s",
                          UserHistoryOperation::min);
#endif
  EnrollUserHistoryOutput(kRelaxationHistoryStart,
                          HistoryRelaxationDamping,
                          "relaxation_inertial_ke_delta_erg");
  EnrollUserHistoryOutput(kRelaxationHistoryStart+1,
                          HistoryRelaxationDamping,
                          "relaxation_inertial_power_erg_s");
  EnrollUserHistoryOutput(kRelaxationHistoryStart+2,
                          HistoryRelaxationDamping,
                          "relaxation_corot_ke_removed_erg");
  EnrollUserHistoryOutput(kRelaxationHistoryStart+3,
                          HistoryRelaxationDamping,
                          "relaxation_corot_power_erg_s");
  EnrollUserHistoryOutput(kLuminosityHistory, HistoryCoreLuminosity,
                          "core_luminosity_injected_erg_s");
#if NRMGFLD_ENABLED
  EnrollUserHistoryOutput(kCoreForceHistoryStart, HistoryGravityDiagnostic,
                          "core_region_full_force_error2");
  EnrollUserHistoryOutput(kCoreForceHistoryStart+1, HistoryGravityDiagnostic,
                          "core_region_full_force_norm2");
#endif
#if NRMGFLD_ENABLED
  const char* transport_names[kTransportHistoryCount] = {
    "boundary_radiative_luminosity_erg_s",
    "shell400_radiative_luminosity_erg_s", "shell400_gas_enthalpy_luminosity_erg_s",
    "shell400_mass_flux_g_s",
    "shell800_radiative_luminosity_erg_s", "shell800_gas_enthalpy_luminosity_erg_s",
    "shell800_mass_flux_g_s",
    "shell1100_radiative_luminosity_erg_s", "shell1100_gas_enthalpy_luminosity_erg_s",
    "shell1100_mass_flux_g_s"};
  for (int n=0; n<kTransportHistoryCount; ++n)
    EnrollUserHistoryOutput(kTransportHistoryStart+n, HistoryTransportBudget,
                           transport_names[n]);
#endif
  if (Globals::my_rank == 0) {
    std::cout << std::scientific << std::setprecision(8)
              << "scf_rsg profile=" << filename
              << " nr=" << profile.radial_points()
              << " nmu=" << profile.angular_points()
              << " omega_rad_s=" << angular_velocity
              << " quadrature_order=" << quadrature_order
              << " atmosphere_rho=" << atmosphere_density
              << " atmosphere_pressure=" << atmosphere_pressure
              << " atmosphere_mode=" << atmosphere_mode
              << " core_mass_g=" << core_mass
              << " core_support_radius_cm=" << core_support_radius
              << " core_luminosity_lsun=" << core_luminosity_lsun
              << " luminosity_heating_radius_cm="
              << luminosity_heating_radius
              << " rebuild_radiative_surface=" << rebuild_radiative_surface
              << " radiative_surface_match_density_g_cm3="
              << radiative_surface_match_density
              << " radiative_surface_superadiabatic_peak="
              << radiative_surface_superadiabatic_peak
              << " radiative_surface_superadiabatic_width_fraction="
              << radiative_surface_superadiabatic_width
#if NRMGFLD_ENABLED
              << " pointwise_fld_surface_cells="
              << pointwise_fld_surface_cells
#endif
              << " surface_refinement_level=" << surface_refinement_level
              << " surface_refinement_use_tracer="
              << surface_refinement_use_tracer
              << " surface_refinement_density_g_cm3=" << surface_density
              << " relaxation_velocity_tau=" << relaxation_velocity_tau
              << " relaxation_taper_start=" << relaxation_taper_start
              << " relaxation_taper_end=" << relaxation_taper_end
              << " relaxation_core_radius_cm=" << relaxation_core_radius
              << " relaxation_core_taper_width_cm="
              << relaxation_core_taper_width
              << " relaxation_core_strength=" << relaxation_core_strength
              << " relaxation_core_tau=" << relaxation_core_tau
              << " G_code=" << gravity_code
              << " frame=inertial\n";
  }
}

namespace {

int SurfaceRefinementCondition(MeshBlock* block) {
  const int relative_level = block->loc.level-root_logical_level;

  // The level-4--6 compact-core hierarchy is seeded by the static refinement
  // regions in the input.  Pin those blocks while AMR follows the surface.
  if (relative_level > surface_refinement_level) return 0;

  Real minimum_fraction = 1.0;
  Real maximum_fraction = 0.0;
  bool density_below_target = false;
  bool density_above_target = false;
  for (int k = block->ks; k <= block->ke; ++k) {
    for (int j = block->js; j <= block->je; ++j) {
      for (int i = block->is; i <= block->ie; ++i) {
        const Real density = block->phydro->u(IDN,k,j,i);
        if (density <= 0.0) continue;
        const Real fraction = std::max(static_cast<Real>(0.0),
            std::min(static_cast<Real>(1.0),
                     block->pscalars->s(0,k,j,i)/density));
        const Real stellar_density = std::max(
            static_cast<Real>(0.0), block->pscalars->s(0,k,j,i));
        minimum_fraction = std::min(minimum_fraction, fraction);
        maximum_fraction = std::max(maximum_fraction, fraction);
        density_below_target = density_below_target
            || stellar_density <= surface_density_code;
        density_above_target = density_above_target
            || stellar_density >= surface_density_code;
      }
    }
  }
  // The tracer interval deliberately follows all partially mixed stellar
  // material and can therefore select a thick volume when rho_atm/rho is not
  // negligible.  MESA-fit models may instead request the much narrower
  // density isosurface alone.
  const bool crosses_surface = surface_refinement_use_tracer
      && maximum_fraction > surface_tracer_lower
      && minimum_fraction < surface_tracer_upper;
  const bool crosses_density = density_below_target && density_above_target;
  const bool resolves_surface = crosses_surface || crosses_density;
  if (resolves_surface && relative_level < surface_refinement_level) return 1;
  if (resolves_surface) return 0;
  return -1;
}

}  // namespace

void MeshBlock::InitUserMeshBlockData(ParameterInput*) {
  AllocateRealUserMeshBlockDataField(1);
  ruser_meshblock_data[0].NewAthenaArray(kRelaxationHistoryCount);
  ruser_meshblock_data[0].ZeroClear();
#if NRMGFLD_ENABLED
  prfld->EnrollOpacityFunction(Opacity);
  for (int face = 0; face < 6; ++face) {
    prfld->marshak_face_boundary[face] = true;
  }
  prfld->marshak_top_alpha = marshak_alpha;
  prfld->marshak_top_erad_ext = external_radiation_energy_code;
  AllocateUserOutputVariables(21);
#else
  AllocateUserOutputVariables(13);
#endif
  SetUserOutputVariableName(0, "T_source");
  SetUserOutputVariableName(1, "stellar_frac");
  SetUserOutputVariableName(2, "radiative_frac");
  SetUserOutputVariableName(3, "Phi_self_mg");
  SetUserOutputVariableName(4, "Phi_core");
  SetUserOutputVariableName(5, "Phi_self_source");
  SetUserOutputVariableName(6, "Phi_self_error");
  SetUserOutputVariableName(7, "force_residual");
  SetUserOutputVariableName(8, "force_scale");
  SetUserOutputVariableName(9, "pressure_accel");
  SetUserOutputVariableName(10, "gravity_accel");
  SetUserOutputVariableName(11, "core_work_density");
  SetUserOutputVariableName(12, "gravity_torque_density");
#if NRMGFLD_ENABLED
  SetUserOutputVariableName(13, "Erad_cgs");
  SetUserOutputVariableName(14, "Tgas_fld");
  SetUserOutputVariableName(15, "Trad_fld");
  SetUserOutputVariableName(16, "radiation_accel");
  SetUserOutputVariableName(17, "full_force_residual");
  SetUserOutputVariableName(18, "full_force_scale");
  SetUserOutputVariableName(19, "fld_diffusion_heating");
  SetUserOutputVariableName(20, "fld_thermal_exchange");
#endif
}

void MeshBlock::ProblemGenerator(ParameterInput*) {
  const Real density_scale = rho_unit;
  const Real momentum_scale = rho_unit*velocity_unit;
  const Real energy_scale = pressure_unit;
#if NRMGFLD_ENABLED
  std::vector<double> quadrature_nodes, quadrature_weights;
  if (pointwise_fld_surface_cells) {
    scf_map::GaussLegendreRule(
        quadrature_order, &quadrature_nodes, &quadrature_weights);
  }
#endif
  for (int k = ks; k <= ke; ++k) {
    const Real z_lower = pcoord->x3f(k)*length_unit;
    const Real z_upper = pcoord->x3f(k+1)*length_unit;
    for (int j = js; j <= je; ++j) {
      const Real y_lower = pcoord->x2f(j)*length_unit;
      const Real y_upper = pcoord->x2f(j+1)*length_unit;
      for (int i = is; i <= ie; ++i) {
        const Real x_lower = pcoord->x1f(i)*length_unit;
        const Real x_upper = pcoord->x1f(i+1)*length_unit;
        const scf_map::Conserved mapped = scf_map::CellAverage(
            profile, x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
            quadrature_order, angular_velocity, gamma_gas,
            atmosphere_model);
        phydro->u(IDN,k,j,i) = mapped.density/density_scale;
        phydro->u(IM1,k,j,i) = mapped.momentum_x/momentum_scale;
        phydro->u(IM2,k,j,i) = mapped.momentum_y/momentum_scale;
        phydro->u(IM3,k,j,i) = mapped.momentum_z/momentum_scale;
#if NRMGFLD_ENABLED
        Real cell_temperature = 0.0;
        Real cell_gas_internal_code = 0.0;
        Real cell_radiation_energy_code = external_radiation_energy_code;
        const bool mixed_surface_cell = mapped.stellar_density > 0.0
            && mapped.atmosphere_density > 0.0;
        if (pointwise_fld_surface_cells && mixed_surface_cell) {
          const SurfaceCellRadiativeAverage split = PointwiseSurfaceCellAverage(
              this, x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
              quadrature_nodes, quadrature_weights);
          cell_temperature = split.density_temperature/mapped.density;
          cell_gas_internal_code = split.gas_energy;
          cell_radiation_energy_code = split.radiation_energy;
        } else if (mapped.stellar_density > 0.0) {
          const LteSplit split = SplitTotalPressureLte(
              this, mapped.density, mapped.pressure);
          cell_temperature = split.temperature;
          cell_gas_internal_code = split.gas_energy;
          cell_radiation_energy_code = split.radiation_energy;
        } else {
          const Real density_code = mapped.density/density_scale;
          const Real pressure_code = mapped.pressure/energy_scale;
#if GENERAL_EOS
          cell_gas_internal_code = peos->EgasFromRhoP(
              density_code, pressure_code);
#else
          cell_gas_internal_code = pressure_code/(gamma_gas-1.0);
#endif
          cell_temperature = GasTemperatureCgs(
              this, density_code, pressure_code);
        }
        Require(std::isfinite(cell_gas_internal_code)
                    && cell_gas_internal_code > 0.0,
                "EOS returned invalid initial gas energy");
        phydro->u(IEN,k,j,i) =
            cell_gas_internal_code+mapped.kinetic_energy/energy_scale;
        prfld->u_gas(k,j,i) = cell_gas_internal_code;
        prfld->u_rad(k,j,i) = cell_radiation_energy_code;
#else
        phydro->u(IEN,k,j,i) = mapped.total_energy/energy_scale;
#endif
#if NSCALARS > 0
        pscalars->s(0,k,j,i) = mapped.stellar_density/density_scale;
#endif
#if NSCALARS > 1
        pscalars->s(1,k,j,i) = mapped.radiative_density/density_scale;
#endif
        const Real rho = std::max(mapped.density, TINY_NUMBER);
#if NRMGFLD_ENABLED
        user_out_var(0,k,j,i) = cell_temperature;
#else
        user_out_var(0,k,j,i) = mapped.density_temperature/rho;
#endif
        user_out_var(1,k,j,i) = mapped.stellar_density/rho;
        user_out_var(2,k,j,i) = mapped.radiative_density/rho;
        const Real x = pcoord->x1v(i)*length_unit;
        const Real y = pcoord->x2v(j)*length_unit;
        const Real z = pcoord->x3v(k)*length_unit;
        const scf_map::State center = profile.Interpolate(std::hypot(x,y), z);
        user_out_var(4,k,j,i) = center.core_potential
            /(velocity_unit*velocity_unit);
        user_out_var(5,k,j,i) = center.gas_potential
            /(velocity_unit*velocity_unit);
#if NRMGFLD_ENABLED
        user_out_var(13,k,j,i) = prfld->u_rad(k,j,i)*energy_scale;
        user_out_var(14,k,j,i) = cell_temperature;
        user_out_var(15,k,j,i) = std::pow(
            std::max(user_out_var(13,k,j,i), TINY_NUMBER)
              /scf_map::kRadiationConstantCgs, 0.25);
#endif
      }
    }
  }
}

void MeshBlock::UserWorkInLoop() {
  ruser_meshblock_data[0].ZeroClear();
  if (relaxation_velocity_tau <= 0.0) return;
  const Real temporal_strength = scf_relaxation::TaperStrength(
      pmy_mesh->time, relaxation_taper_start, relaxation_taper_end);
  if (temporal_strength <= 0.0 && relaxation_core_radius_code < 0.0) return;
  const Real dt = pmy_mesh->dt;
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      const Real y = pcoord->x2v(j);
      for (int i = is; i <= ie; ++i) {
        const Real density = phydro->u(IDN,k,j,i);
        if (!(density > 0.0)) continue;
        const Real stellar_fraction = std::max(static_cast<Real>(0.0),
            std::min(static_cast<Real>(1.0),
                     pscalars->s(0,k,j,i)/density));
        if (stellar_fraction <= 0.0) continue;
        const Real vx = phydro->u(IM1,k,j,i)/density;
        const Real vy = phydro->u(IM2,k,j,i)/density;
        const Real vz = phydro->u(IM3,k,j,i)/density;
        const Real radius = std::sqrt(
            pcoord->x1v(i)*pcoord->x1v(i)+y*y+pcoord->x3v(k)*pcoord->x3v(k));
        const Real core_weight = scf_relaxation::CoreWeight(
            radius, relaxation_core_radius_code,
            relaxation_core_taper_width_code);
        const Real rate = scf_relaxation::CombinedRate(
            temporal_strength, core_weight, relaxation_core_strength,
            relaxation_velocity_tau, relaxation_core_tau);
        if (rate <= 0.0) continue;
        const Real dvx = vx+angular_velocity_code*y;
        const Real dvy = vy-angular_velocity_code*pcoord->x1v(i);
        const Real corot_kinetic = 0.5*density*(dvx*dvx+dvy*dvy+vz*vz);
        const Real factor = std::exp(-stellar_fraction*dt*rate);
        const auto velocity = scf_relaxation::DampTowardCorotation(
            vx, vy, vz, pcoord->x1v(i), y, angular_velocity_code, factor);
        const Real old_kinetic = 0.5*density*(vx*vx+vy*vy+vz*vz);
        const Real new_kinetic = 0.5*density*(velocity.x*velocity.x
            +velocity.y*velocity.y+velocity.z*velocity.z);
        const Real kinetic_delta = new_kinetic-old_kinetic;
        phydro->u(IM1,k,j,i) = density*velocity.x;
        phydro->u(IM2,k,j,i) = density*velocity.y;
        phydro->u(IM3,k,j,i) = density*velocity.z;
        // Change total energy by exactly the kinetic-energy change so the
        // gas internal energy and the implicit FLD cache remain untouched.
        phydro->u(IEN,k,j,i) += kinetic_delta;
        phydro->w(IVX,k,j,i) = velocity.x;
        phydro->w(IVY,k,j,i) = velocity.y;
        phydro->w(IVZ,k,j,i) = velocity.z;
        const Real volume = pcoord->GetCellVolume(k,j,i);
        const Real corot_kinetic_removed = corot_kinetic*(1.0-factor*factor);
        ruser_meshblock_data[0](0) += kinetic_delta*volume;
        ruser_meshblock_data[0](1) += kinetic_delta*volume
            /std::max(dt, TINY_NUMBER);
        ruser_meshblock_data[0](2) += corot_kinetic_removed*volume;
        ruser_meshblock_data[0](3) += corot_kinetic_removed*volume
            /std::max(dt, TINY_NUMBER);
      }
    }
  }
}

void MeshBlock::UserWorkBeforeOutput(ParameterInput*) {
  UpdateGravityDiagnostics(this);
#if NRMGFLD_ENABLED
  UpdateTaperRadiationDiagnostics(this);
#endif
}
