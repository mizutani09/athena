//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file fld.cpp
//! \brief implementation of functions in class FLD

// C headers

// C++ headers
#include <algorithm>  // max()
#include <cmath>      // abs()
#include <iostream>
#include <limits>
#include <sstream>    // sstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()
#include <cctype>     // tolower()
#include <cstdlib>    // getenv()
#include <vector>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../bvals/bvals_interfaces.hpp"
#include "../bvals/cc/bvals_cc.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "../utils/buffer_utils.hpp"
#include "../utils/nrfld_prototype_flags.hpp"
#include "fld.hpp"

namespace {

// WOR-112: account for magnetic energy in the general-EOS FLD exchange.
// Read face fields directly so this remains current across MHD stages.
Real MagneticEnergyAt(const MeshBlock *pmb, const int k,
                      const int j, const int i) {
#if MAGNETIC_FIELDS_ENABLED
  const FaceField &b = pmb->pfield->b;
  const Real bx = 0.5*(b.x1f(k,j,i) + b.x1f(k,j,i+1));
  const Real by = 0.5*(b.x2f(k,j,i) + b.x2f(k,j+1,i));
  const Real bz = 0.5*(b.x3f(k,j,i) + b.x3f(k+1,j,i));
  return 0.5*(bx*bx + by*by + bz*bz);
#else
  (void)pmb; (void)k; (void)j; (void)i;
  return 0.0;
#endif
}

struct EnvironmentFlag {
  bool present{false};
  bool value{false};
  bool valid{true};
};

EnvironmentFlag ReadEnvironmentFlag(const char *name) {
  EnvironmentFlag result;
  const char *raw = std::getenv(name);
  if (raw == nullptr) return result;
  result.present = true;
  std::string value(raw);
  for (char &c : value) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  // An empty value preserves the historical presence-based behavior.  A
  // literal zero (and its common spellings) is explicitly disabled.
  if (value.empty() || value == "1" || value == "true" || value == "yes"
      || value == "on") {
    result.value = true;
  } else if (value == "0" || value == "false" || value == "no"
             || value == "off") {
    result.value = false;
  } else {
    result.valid = false;
  }
  return result;
}

std::string Lowercase(std::string value) {
  for (char &c : value) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return value;
}

}  // namespace


inline void DefaultOpacity(MeshBlock *pmb, AthenaArray<Real> &u_fld,
              AthenaArray<Real> &prim) {
  FLD *prfld = pmb->prfld;
  int kl=pmb->ks, ku=pmb->ke;
  int jl=pmb->js, ju=pmb->je;
  int il=pmb->is-NGHOST, iu=pmb->ie+NGHOST;
  if (pmb->block_size.nx2 > 1) {
    jl -= NGHOST;
    ju += NGHOST;
  }
  if (pmb->block_size.nx3 > 1) {
    kl -= NGHOST;
    ku += NGHOST;
  }
  for(int k=kl; k<=ku; ++k) {
    for(int j=jl; j<=ju; ++j) {
#pragma omp simd
      for(int i=il; i<=iu; ++i) {
        prfld->sigma_p(k,j,i) = prfld->const_opacity*prim(IDN,k,j,i);
        prfld->sigma_r(k,j,i) = prfld->const_opacity*prim(IDN,k,j,i);
      }
    }
  }

}

//----------------------------------------------------------------------------------------
//! \fn FLD::FLD(MeshBlock *pmb, ParameterInput *pin)
//! \brief FLD constructor
FLD::FLD(MeshBlock *pmb, ParameterInput *pin) :
    pmy_block(pmb),
    u_gas(pmb->ncells3, pmb->ncells2, pmb->ncells1),
    u_rad(pmb->ncells3, pmb->ncells2, pmb->ncells1),
    u_rad1(pmb->ncells3, pmb->ncells2, pmb->ncells1),
    coarse_u_rad(pmb->ncc3, pmb->ncc2, pmb->ncc1),
    sigma_p(pmb->ncells3,pmb->ncells2,pmb->ncells1),
    sigma_r(pmb->ncells3,pmb->ncells2,pmb->ncells1),
    empty_flux{AthenaArray<Real>(), AthenaArray<Real>(), AthenaArray<Real>()},
    u_rad_flux{ {pmb->ncells3, pmb->ncells2, pmb->ncells1+1},
            {pmb->ncells3, pmb->ncells2+1, pmb->ncells1,
             (pmb->pmy_mesh->f2 ? AthenaArray<Real>::DataStatus::allocated :
              AthenaArray<Real>::DataStatus::empty)},
            {pmb->ncells3+1, pmb->ncells2, pmb->ncells1,
             (pmb->pmy_mesh->f3 ? AthenaArray<Real>::DataStatus::allocated :
              AthenaArray<Real>::DataStatus::empty)}
    },
    u_rad_fldbvar(pmb, &u_rad, &coarse_u_rad, u_rad_flux,
                  CellCenteredBoundaryVariable::max_phys_id, true),
    refinement_idx_(),
    is_couple(), only_rad(), cut_diff(), include_radiation_force(),
    radiation_pressure_in_riemann(true),
    fixed_flux_limiter(),
    fixed_u_rad(), include_mixed_frame_terms(), implicit_mixed_frame_drift(true),
    mixed_frame_ledger_limit(0), mixed_frame_ledger_count(0),
    mixed_frame_transport(true),
    hydro_top_outflow_diode(false),
    marshak_top_boundary(), marshak_top_alpha(0.5), marshak_top_erad_ext(0.0)
    {
  const char *removed_parameters[] = {"reduced_c_factor", "cut_Pnablav"};
  for (const char *name : removed_parameters) {
    if (pin->DoesParameterExist("fld", name)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
          << "fld/" << name << " is no longer supported and must be removed."
          << " The reduced speed of light and the old P.nabla.v switch are not"
          << " implemented by NR-FLD.";
      ATHENA_ERROR(msg);
    }
  }
  marshak_dface.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  marshak_dface_all.NewAthenaArray(6, pmb->ncells3, pmb->ncells2,
                                  pmb->ncells1);
  for (int face=0; face<6; ++face) {
    marshak_face_boundary[face] = false;
    fixed_face_flux_boundary[face] = false;
    fixed_face_flux_outward[face] = 0.0;
  }
  is_couple = pin->GetOrAddBoolean("fld", "is_couple", true);
  only_rad = pin->GetOrAddBoolean("fld", "only_rad", false);
  cut_diff = pin->GetOrAddBoolean("fld", "cut_diff", false);
  include_radiation_force =
      pin->GetOrAddBoolean("fld", "include_radiation_force", true);
  radiation_pressure_in_riemann = pin->GetOrAddBoolean(
      "fld", "radiation_pressure_in_riemann", true);
  // D is the selected Cartesian face closure. Keep the comparison methods
  // selectable so the WOR-238 diagnostics remain reproducible on this branch.
  const std::string wor238_face_method = pin->GetOrAddString(
      "fld", "wor238_face_method", "D");
  if (wor238_face_method == "A") wor238_face_method_ = 0;
  else if (wor238_face_method == "B") wor238_face_method_ = 1;
  else if (wor238_face_method == "C") wor238_face_method_ = 2;
  else if (wor238_face_method == "D") wor238_face_method_ = 3;
  else if (wor238_face_method == "D_normal_only") wor238_face_method_ = 4;
  else if (wor238_face_method == "E_owner_ghost") wor238_face_method_ = 5;
  else {
    std::stringstream msg;
    msg << "WOR-238: fld/wor238_face_method must be A, B, C, D, "
           "D_normal_only, or E_owner_ghost";
    ATHENA_ERROR(msg);
  }
  if (wor238_face_method_ == 3 &&
      std::string(COORDINATE_SYSTEM) != "cartesian") {
    std::stringstream msg;
    msg << "WOR-238 D face closure requires Cartesian coordinates; "
           "use an explicit alternative until the metric-aware face "
           "gradient is implemented";
    ATHENA_ERROR(msg);
  }
  if (pmb->gid == 0) {
    std::cout << "[FLD_FACE_CLOSURE] method=" << wor238_face_method
              << " default=D evaluation="
              << (wor238_face_method_ == 3 ? "direct_face_full_gradient"
                                           : "diagnostic_variant")
              << " shared_lambda_zeta="
              << ((wor238_face_method_ == 1 || wor238_face_method_ == 3
                   || wor238_face_method_ == 4) ? 1 : 0)
              << std::endl;
  }
  radiation_force_density_floor_factor_ = pin->GetOrAddReal(
      "fld", "radiation_force_density_floor_factor", 0.0);
  if (!std::isfinite(radiation_force_density_floor_factor_)
      || radiation_force_density_floor_factor_ < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "fld/radiation_force_density_floor_factor must be finite and "
        << "non-negative (zero disables the atmosphere mask).";
    ATHENA_ERROR(msg);
  }
  fixed_flux_limiter = pin->GetOrAddBoolean("fld", "fixed_flux_limiter", false);
  stage_diagnostics_ = pin->GetOrAddBoolean("fld", "stage_diagnostics", false);
  if (stage_diagnostics_) {
    stage_diagnostic_interval_ = pin->GetOrAddInteger(
        "fld", "stage_diagnostic_interval", 1000);
    stage_diagnostic_first_cycles_ = pin->GetOrAddInteger(
        "fld", "stage_diagnostic_first_cycles", 3);
    stage_diagnostic_start_ = pin->GetOrAddReal(
        "fld", "stage_diagnostic_start", 0.0);
    stage_diagnostic_end_ = pin->GetOrAddReal(
        "fld", "stage_diagnostic_end", std::numeric_limits<Real>::max());
    if (stage_diagnostic_interval_ <= 0 || stage_diagnostic_first_cycles_ < 0
        || !std::isfinite(stage_diagnostic_start_)
        || !std::isfinite(stage_diagnostic_end_)
        || stage_diagnostic_end_ < stage_diagnostic_start_
        || MAGNETIC_FIELDS_ENABLED || GENERAL_EOS || !NON_BAROTROPIC_EOS
        || std::string(COORDINATE_SYSTEM) != "cartesian"
        || pmb->pmy_mesh->multilevel
        || (!fixed_flux_limiter && std::string(PROBLEM_GENERATOR) != "nrfld_shock_tube")) {
      std::stringstream msg;
      msg << "stage_diagnostics requires a uniform Cartesian ideal-gas "
          << "hydro mesh, fixed limiter (or nrfld_shock_tube), and valid sampling settings.";
      ATHENA_ERROR(msg);
    }
  }
  fixed_u_rad = pin->GetOrAddBoolean("fld", "fixed_u_rad", false);
  include_mixed_frame_terms =
      pin->GetOrAddBoolean("fld", "include_mixed_frame_terms", true);
  const bool test_c_problem =
      std::string(PROBLEM_GENERATOR) == "nrfld_diff_amr_interface";
  const bool mach5_problem =
      std::string(PROBLEM_GENERATOR) == "nrfld_radiative_shock"
      && pin->GetOrAddString("problem", "problem_type", "") == "mach5";
  const bool protostar_problem =
      std::string(PROBLEM_GENERATOR) == "protostellar_core_fld";
  // Use the conservative common-face operator by default on multilevel meshes.
  // The guards below still reject unsupported equation/mesh combinations.
  NRFLDPrototype::ConfigureDefault(pmb->pmy_mesh->multilevel,
      test_c_problem, mach5_problem,
      fixed_flux_limiter);
  if (NRFLDPrototype::Legacy()
      && NRFLDPrototype::Flag("ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE")) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "ATHENA_NRFLD_LEGACY_INTERFACE and "
        << "ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE cannot both be 1.";
    ATHENA_ERROR(msg);
  }
  if (pmb->pmy_mesh->multilevel && !NRFLDPrototype::Enabled()
      && !NRFLDPrototype::Legacy()) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "Multilevel (AMR/SMR) NR-FLD has no validated conservative "
        << "default for this problem. Validate its conservative path "
        << "before production use. "
        << "ATHENA_NRFLD_LEGACY_INTERFACE=1 selects the nonconservative "
        << "operator for A/B diagnostics only.";
    ATHENA_ERROR(msg);
  }
  if (NRFLDPrototype::Enabled()) {
    const bool variable_trial = NRFLDPrototype::VariableLimiterTrial();
    const bool test_c = test_c_problem;
    const bool mach5 = mach5_problem && NRFLDPrototype::Mach5Trial();
    bool periodic = true;
    for (int face=0; face<6; ++face)
      periodic &= pmb->pmy_mesh->mesh_bcs[face] == BoundaryFlag::periodic;
    const Real dx1 = (pmb->block_size.x1max-pmb->block_size.x1min)
        /pmb->block_size.nx1;
    const Real dx2 = (pmb->block_size.x2max-pmb->block_size.x2min)
        /pmb->block_size.nx2;
    const Real dx3 = (pmb->block_size.x3max-pmb->block_size.x3min)
        /pmb->block_size.nx3;
    const bool cubic = std::abs(dx2/dx1-1.0) < 1.0e-12
        && std::abs(dx3/dx1-1.0) < 1.0e-12;
    const bool mach5_boundaries =
        pmb->pmy_mesh->mesh_bcs[0] == BoundaryFlag::user
        && pmb->pmy_mesh->mesh_bcs[1] == BoundaryFlag::user
        && pmb->pmy_mesh->mesh_bcs[2] == BoundaryFlag::periodic
        && pmb->pmy_mesh->mesh_bcs[3] == BoundaryFlag::periodic
        && pmb->pmy_mesh->mesh_bcs[4] == BoundaryFlag::periodic
        && pmb->pmy_mesh->mesh_bcs[5] == BoundaryFlag::periodic;
    if (std::string(COORDINATE_SYSTEM) != "cartesian"
          || ((is_couple || !only_rad) && !NRFLDPrototype::CoupledTrial())
          || ((is_couple || !only_rad) && NRFLDPrototype::DifferenceJv())
          || (NRFLDPrototype::CenteredFaceTrial()
              && NRFLDPrototype::DifferenceJv())
          || (NRFLDPrototype::Flag("ATHENA_NRFLD_CENTERED_FACE_TRIAL") && !test_c)
          || (NRFLDPrototype::Flag("ATHENA_WOR92_CENTERED_FACE_TRIAL")
              && !protostar_problem)
          || (NRFLDPrototype::TangentialReconstruction()
              && !NRFLDPrototype::SharedCoeff())
          || (NRFLDPrototype::SeriesResistance()
              && (!test_c || !NRFLDPrototype::SharedCoeff()
                  || (!fixed_flux_limiter && (is_couple || !only_rad))))
          || cut_diff
          || (!fixed_flux_limiter && !variable_trial)
          || fixed_u_rad || !cubic
          || (test_c && (include_mixed_frame_terms || !periodic))
          || (protostar_problem && !periodic)
          || (mach5 && (!fixed_flux_limiter || !is_couple || only_rad
                        || !mach5_boundaries))
          || (pmb->pmy_mesh->adaptive && !NRFLDPrototype::RegridTrial())) {
      std::stringstream msg;
      msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
          << "Conservative NR-FLD currently requires a Cartesian "
          << "cubic mesh and supported solver options. "
          << "The centered-face trial is limited to Test C and requires "
          << "assembled Jv. Coupling also requires assembled Jv, "
          << "and variable limiters must "
          << "stay frozen within each solve. "
          << "Tangential reconstruction requires shared coefficients. "
          << "Series resistance requires Test C with shared coefficients, "
          << "and a fixed limiter when gas is coupled. "
          << "Adaptive regrid requires the conservative regrid mode.";
      ATHENA_ERROR(msg);
    }
  }
  if (Globals::my_rank == 0) {
    static bool reported_interface_mode = false;
    if (!reported_interface_mode) {
      reported_interface_mode = true;
      if (pmb->pmy_mesh->multilevel && NRFLDPrototype::Legacy()) {
        std::cout << "### WARNING: multilevel NR-FLD uses the nonconservative "
                  << "legacy coarse/fine operator for A/B diagnostics."
                  << std::endl;
      }
      std::cout << "[NRFLD_INTERFACE_MODE] path="
                << (NRFLDPrototype::Enabled() ? "conservative" : "legacy")
                << " selection="
                << (NRFLDPrototype::Legacy() ? "explicit_legacy"
                    : NRFLDPrototype::Flag("ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE")
                        ? "explicit_prototype"
                    : NRFLDPrototype::DefaultEnabled() ? "supported_default"
                    : "unvalidated_problem") << std::endl;
      if (NRFLDPrototype::Enabled()) {
        std::cout << "[NRFLD_CONSERVATIVE_CONFIG] shared_coeff="
                  << NRFLDPrototype::SharedCoeff()
                  << " difference_jv=" << NRFLDPrototype::DifferenceJv()
                  << " variable_limiter_trial="
                  << NRFLDPrototype::VariableLimiterTrial()
                  << " coupled_trial=" << NRFLDPrototype::CoupledTrial()
                  << " tangential_reconstruction="
                  << NRFLDPrototype::TangentialReconstruction()
                  << " series_resistance=" << NRFLDPrototype::SeriesResistance()
                  << " mach5_trial=" << NRFLDPrototype::Mach5Trial()
                  << std::endl;
      }
    }
  }
  implicit_mixed_frame_drift =
      pin->GetOrAddBoolean("fld", "implicit_mixed_frame_drift", true);
  mixed_frame_ledger_limit = pin->GetOrAddInteger("fld", "mixed_frame_ledger_limit", 0);
  if (mixed_frame_ledger_limit < 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "fld/mixed_frame_ledger_limit must be non-negative.";
    ATHENA_ERROR(msg);
  }
  if (!implicit_mixed_frame_drift && !fixed_flux_limiter) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "Explicit q*v.grad(Er) comparison requires fixed_flux_limiter=true.";
    ATHENA_ERROR(msg);
  }
  const EnvironmentFlag force_diagnostics =
      ReadEnvironmentFlag("ATHENA_FLD_FORCE_DIAGNOSTICS");
  if (!force_diagnostics.valid) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "ATHENA_FLD_FORCE_DIAGNOSTICS accepts 0/1 (also false/true, "
        << "no/yes, off/on).";
    ATHENA_ERROR(msg);
  }
  force_diagnostic_verbosity_ = pin->GetOrAddInteger(
      "fld", "force_diagnostic_verbosity", force_diagnostics.value ? 2 : 0);
  force_diagnostic_rank_ =
      pin->GetOrAddInteger("fld", "force_diagnostic_rank", 0);
  force_diagnostic_gid_ =
      pin->GetOrAddInteger("fld", "force_diagnostic_gid", 0);
  if (force_diagnostic_verbosity_ < 0 || force_diagnostic_verbosity_ > 2 ||
      force_diagnostic_rank_ < 0 || force_diagnostic_rank_ >= Globals::nranks ||
      force_diagnostic_gid_ < 0 || force_diagnostic_gid_ >= pmb->pmy_mesh->nbtotal) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "fld/force_diagnostic_verbosity must be 0 (off), 1 (summary), "
        << "or 2 (profile), and the selected rank/gid must exist.";
    ATHENA_ERROR(msg);
  }
  // FLD is constructed once per MeshBlock, while ParameterInput is shared by
  // all blocks.  GetOrAdd* adds defaults on the first construction, so keep
  // the original "was explicitly present" state for all later blocks.
  static ParameterInput *resolved_pin = nullptr;
  static bool mixed_transport_in_input = false;
  if (resolved_pin != pin) {
    mixed_transport_in_input =
        pin->DoesParameterExist("fld", "mixed_frame_transport") != 0;
    resolved_pin = pin;
  }
  mixed_frame_transport =
      pin->GetOrAddBoolean("fld", "mixed_frame_transport", true);

  // Accept old input files specifying the sole supported value, but do not
  // expose pressure coupling as a selectable numerical mode.
  if (pin->DoesParameterExist("fld", "pressure_coupling") &&
      Lowercase(pin->GetString("fld", "pressure_coupling")) != "source") {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "fld/pressure_coupling is no longer selectable; remove it "
        << "(radiation pressure uses source coupling).";
    ATHENA_ERROR(msg);
  }

  if (std::getenv("ATHENA_FLD_PRESSURE_IN_FLUX") != nullptr ||
      std::getenv("ATHENA_FLD_GAS_HLLC_SOURCE_ONLY") != nullptr) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "ATHENA_FLD_PRESSURE_IN_FLUX and ATHENA_FLD_GAS_HLLC_SOURCE_ONLY "
        << "are no longer supported; radiation pressure uses source coupling.";
    ATHENA_ERROR(msg);
  }
  const EnvironmentFlag disable_mixed =
      ReadEnvironmentFlag("ATHENA_FLD_DISABLE_MIXED_FRAME");
  if (!disable_mixed.valid) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "ATHENA_FLD_* switches accept 0/1 (also false/true, "
        << "no/yes, off/on); an unrecognized value was supplied.";
    ATHENA_ERROR(msg);
  }
  if (disable_mixed.value && mixed_transport_in_input && mixed_frame_transport) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl
        << "ATHENA_FLD_DISABLE_MIXED_FRAME=1 conflicts with "
        << "fld/mixed_frame_transport=true; select one transport setting.";
    ATHENA_ERROR(msg);
  }
  if (disable_mixed.value) mixed_frame_transport = false;
  if (pmb->gid == 0) {
    if (disable_mixed.present) {
      std::cout << "WARNING: ATHENA_FLD_DISABLE_MIXED_FRAME is deprecated; "
                << "use fld/mixed_frame_transport (and "
                << "fld/include_mixed_frame_terms for the source); value "
                << (disable_mixed.value ? "disabled" : "enabled") << ".\n";
    }
    std::cout << "FLD_PRESSURE_COUPLING mode="
              << (PressureCoupled() ? "source" : "off")
              << " active=" << PressureCoupled()
              << " source_force=" << PressureCoupled()
              << " pressure_flux=0"
              << " mixed_frame_source="
              << MixedFrameCoupled()
              << " implicit_mixed_frame_drift=" << implicit_mixed_frame_drift
              << " mixed_frame_ledger_limit=" << mixed_frame_ledger_limit
              << " mixed_frame_transport=" << mixed_frame_transport
              << " is_couple=" << is_couple << " only_rad=" << only_rad
              << " include_radiation_force=" << include_radiation_force
              << " riemann_pressure=" << RiemannPressureCoupled()
              << std::endl;
  }

  pmb->RegisterMeshBlockData(u_gas);
  pmb->RegisterMeshBlockData(u_rad);

  // If user-requested time integrator is type 3S*, allocate additional memory registers
  std::string integrator = pin->GetOrAddString("time", "integrator", "vl2");
  if (integrator == "ssprk5_4" || STS_ENABLED)
    // future extension may add "int nregister" to Hydro class
    u_rad2.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);

  // If STS RKL2, allocate additional memory registers
  if (STS_ENABLED) {
    std::string sts_integrator = pin->GetOrAddString("time", "sts_integrator", "rkl2");
    if (sts_integrator == "rkl2") {
      u_rad0.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
      u_rad_fl_div.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
    }
  }

  // "Enroll" in SMR/AMR by adding to vector of pointers in MeshRefinement class
  if (pmb->pmy_mesh->multilevel) {
    refinement_idx = pmy_block->pmr->AddToRefinement(&u_rad, &coarse_u_rad);
  }

  // Enroll CellCenteredBoundaryVariable object for advection
  u_rad_fldbvar.bvar_index = pmb->pbval->bvars.size();
  pmb->pbval->bvars.push_back(&u_rad_fldbvar);
  pmb->pbval->prfldbvar = &u_rad_fldbvar;
  pmb->pbval->bvars_main_int.push_back(&u_rad_fldbvar); // for main integration

  if (wor238_face_method_ == 5) {
    bool periodic=true;
    for (int face=0; face<2*pmb->pmy_mesh->ndim; ++face)
      periodic &= pmb->pmy_mesh->mesh_bcs[face] == BoundaryFlag::periodic;
    if (pmb->pmy_mesh->multilevel || pmb->pmy_mesh->shear_periodic
        || std::string(COORDINATE_SYSTEM) != "cartesian" || !periodic) {
      std::stringstream msg;
      msg << "WOR-238 E_owner_ghost trial requires same-level, periodic "
             "Cartesian, non-shearing blocks";
      ATHENA_ERROR(msg);
    }
    wor238_owned_coeff_.NewAthenaArray(2,pmb->ncells3,pmb->ncells2,
                                      pmb->ncells1);
    wor238_coeff_bvar_.reset(new CellCenteredBoundaryVariable(
        pmb,&wor238_owned_coeff_,&wor238_coarse_coeff_,empty_flux,
        CellCenteredBoundaryVariable::max_phys_id,false));
    wor238_coeff_bvar_->bvar_index=pmb->pbval->bvars.size();
    pmb->pbval->bvars.push_back(wor238_coeff_bvar_.get());
    pmb->pbval->bvars_main_int.push_back(wor238_coeff_bvar_.get());
  }

  // Allocate memory for scratch arrays
  Mesh *pm = pmy_block->pmy_mesh;
  rad_state_cc_.NewAthenaArray(RadFLD::NRAD_FACE_STATE,
                               pmb->ncells3, pmb->ncells2, pmb->ncells1);
  rad_statel_.NewAthenaArray(RadFLD::NRAD_FACE_STATE, pmb->ncells1);
  rad_stater_.NewAthenaArray(RadFLD::NRAD_FACE_STATE, pmb->ncells1);
  rad_statelb_.NewAthenaArray(RadFLD::NRAD_FACE_STATE, pmb->ncells1);
  rad_face_l[X1DIR].NewAthenaArray(RadFLD::NRAD_FACE_STATE,
                                   pmb->ncells3, pmb->ncells2, pmb->ncells1+1);
  rad_face_r[X1DIR].NewAthenaArray(RadFLD::NRAD_FACE_STATE,
                                   pmb->ncells3, pmb->ncells2, pmb->ncells1+1);
  rad_face_g[X1DIR].NewAthenaArray(pmb->ncells3, pmb->ncells2,
                                  pmb->ncells1+1);
  if (pm->f2) {
    rad_face_l[X2DIR].NewAthenaArray(RadFLD::NRAD_FACE_STATE,
                                     pmb->ncells3, pmb->ncells2+1, pmb->ncells1);
    rad_face_r[X2DIR].NewAthenaArray(RadFLD::NRAD_FACE_STATE,
                                     pmb->ncells3, pmb->ncells2+1, pmb->ncells1);
    rad_face_g[X2DIR].NewAthenaArray(pmb->ncells3, pmb->ncells2+1,
                                    pmb->ncells1);
  }
  if (pm->f3) {
    rad_face_l[X3DIR].NewAthenaArray(RadFLD::NRAD_FACE_STATE,
                                     pmb->ncells3+1, pmb->ncells2, pmb->ncells1);
    rad_face_r[X3DIR].NewAthenaArray(RadFLD::NRAD_FACE_STATE,
                                     pmb->ncells3+1, pmb->ncells2, pmb->ncells1);
    rad_face_g[X3DIR].NewAthenaArray(pmb->ncells3+1, pmb->ncells2,
                                    pmb->ncells1);
  }
  x1face_area_.NewAthenaArray(pmb->ncells1+1);
  if (pm->f2) {
    x2face_area_.NewAthenaArray(pmb->ncells1);
    x2face_area_p1_.NewAthenaArray(pmb->ncells1);
  }
  if (pm->f3) {
    x3face_area_.NewAthenaArray(pmb->ncells1);
    x3face_area_p1_.NewAthenaArray(pmb->ncells1);
  }
  cell_volume_.NewAthenaArray(pmb->ncells1);
  dflx_.NewAthenaArray(pmb->ncells1);

  // set a default opacity function
  opacity_function_ = DefaultOpacity;

  // set constants
  Real c_ph_dim = 2.99792458e10; // speed of light in cm s^-1
  Real a_r_dim = 7.5657e-15; // radiation constant in erg cm^-3 K^-4
  Real R_gas = 8.3144621e7; // gas constant in erg K^-1 mol^-1
  Real const_opacity_dim = pin->GetOrAddReal("fld", "const_opacity", 0.4); //caution: in cm^2 g^-1

  Real rho_unit = pin->GetReal("hydro", "rho_unit");
  Real egas_unit = pin->GetReal("hydro", "egas_unit");
  Real pres_unit = egas_unit;
  Real vel_unit = std::sqrt(pres_unit/rho_unit);

  Real time_unit = pin->GetOrAddReal("hydro", "time_unit", -1.0);
  Real leng_unit = pin->GetOrAddReal("hydro", "leng_unit", -1.0);
  if (time_unit < 0.0 && leng_unit < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::FLD]" << std::endl;
    msg << "time_unit or leng_unit must be specified in block 'hydro'.";
    ATHENA_ERROR(msg);
  } else if (time_unit > 0.0 && leng_unit > 0.0) {
    std::stringstream msg;
    msg << "time_unit and leng_unit cannot be specified at the same time.";
    ATHENA_ERROR(msg);
  }
  if (time_unit < 0.0) time_unit = leng_unit/vel_unit;
  if (leng_unit < 0.0) leng_unit = vel_unit*time_unit;

  Real T_unit;
#if GENERAL_EOS
  T_unit = pin->GetReal("hydro", "T_unit");
#else
  Real mu = pin->GetReal("hydro", "mu");
  T_unit = pres_unit/rho_unit*mu/R_gas;
#endif
  c_ph = c_ph_dim/vel_unit;
  a_r = a_r_dim/(egas_unit/std::pow(T_unit, 4));
  stage_diagnostic_temperature_unit_ = T_unit;
  const_opacity = const_opacity_dim*leng_unit*rho_unit; // to be multiplied by rho

  // std::cout << "c_ph in sim: " << c_ph << std::endl;
  // std::cout << "a_r in sim: " << a_r << std::endl;
  // std::cout << "const_opacity in sim: " << const_opacity << std::endl;
}

void FLD::EnrollOpacityFunction(FLDOpacityFunc MyOpacityFunction) {
  opacity_function_ = MyOpacityFunction;
}

void FLD::UpdateOpacity(MeshBlock *pmb, AthenaArray<Real> &u_rad_fld,
                        AthenaArray<Real> &prim) {
  if (opacity_function_ == nullptr) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [FLD::UpdateOpacity]" << std::endl
        << "No opacity callback has been enrolled.";
    ATHENA_ERROR(msg);
  }
  opacity_function_(pmb, u_rad_fld, prim);

  // Opacity callbacks own the physical opacity model, but not this switch.
  // sigma_P controls thermal exchange; sigma_R remains available for
  // radiation transport when coupling is disabled.
  if (!is_couple) sigma_p.ZeroClear();

  // Transparent material is a supported FLD limit, but a negative or
  // non-finite opacity has no meaningful closure interpretation.  Check the
  // callback output here so the error identifies the producing cell instead
  // of surfacing later as a NaN in a face coefficient.
  for (int k = 0; k < sigma_r.GetDim3(); ++k) {
    for (int j = 0; j < sigma_r.GetDim2(); ++j) {
      for (int i = 0; i < sigma_r.GetDim1(); ++i) {
        if (!std::isfinite(sigma_r(k,j,i)) || sigma_r(k,j,i) < 0.0) {
          std::stringstream msg;
          msg << "### FATAL ERROR in FLD opacity callback" << std::endl
              << "Rosseland opacity at (k,j,i)=(" << k << "," << j << ","
              << i << ") is " << sigma_r(k,j,i)
              << "; opacity must be finite and non-negative." << std::endl;
          ATHENA_ERROR(msg);
        }
        if (!std::isfinite(sigma_p(k,j,i)) || sigma_p(k,j,i) < 0.0) {
          std::stringstream msg;
          msg << "### FATAL ERROR in FLD opacity callback" << std::endl
              << "Planck opacity at (k,j,i)=(" << k << "," << j << ","
              << i << ") is " << sigma_p(k,j,i)
              << "; opacity must be finite and non-negative." << std::endl;
          ATHENA_ERROR(msg);
        }
      }
    }
  }

  if (!opacity_contract_diagnostic_printed_ && pmb->gid == 0 &&
      std::getenv("ATHENA_FLD_OPACITY_DIAGNOSTICS") != nullptr) {
    Real max_sigma_p = 0.0;
    Real max_sigma_r = 0.0;
    for (int k = 0; k < sigma_p.GetDim3(); ++k) {
      for (int j = 0; j < sigma_p.GetDim2(); ++j) {
        for (int i = 0; i < sigma_p.GetDim1(); ++i) {
          max_sigma_p = std::max(max_sigma_p, std::abs(sigma_p(k,j,i)));
          max_sigma_r = std::max(max_sigma_r, std::abs(sigma_r(k,j,i)));
        }
      }
    }
    std::cout << "FLD_OPACITY_CONTRACT is_couple=" << is_couple
              << " sigma_p_max=" << max_sigma_p
              << " sigma_r_max=" << max_sigma_r << std::endl;
    opacity_contract_diagnostic_printed_ = true;
  }
}


//----------------------------------------------------------------------------------------
//! \fn FLD::~FLD()
//! \brief FLD destructor
FLD::~FLD() {
}


//----------------------------------------------------------------------------------------
//! \fn void FLD::LoadHydroVariables(const AthenaArray<Real> &w,
//!                                  const AthenaArray<Real> &hydro_u,
//!                                  AthenaArray<Real> &fld_u_gas)
//! \brief Load gas energy from the conserved active state
void FLD::LoadHydroVariables(const AthenaArray<Real> &w,
                             const AthenaArray<Real> &hydro_u,
                             AthenaArray<Real> &fld_u_gas) {
  if(only_rad && pmy_block->pmy_mesh->dt > 0.0) return;
  int il = pmy_block->is - NGHOST, iu = pmy_block->ie + NGHOST;
  int jl = pmy_block->js, ju = pmy_block->je;
  int kl = pmy_block->ks, ku = pmy_block->ke;
  if (pmy_block->pmy_mesh->f2)
    jl -= NGHOST, ju += NGHOST;
  if (pmy_block->pmy_mesh->f3)
    kl -= NGHOST, ku += NGHOST;
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
#if GENERAL_EOS
        const bool active = k >= pmy_block->ks && k <= pmy_block->ke
                         && j >= pmy_block->js && j <= pmy_block->je
                         && i >= pmy_block->is && i <= pmy_block->ie;
        if (active) {
          // The independently interpolated inverse EOS table is not the exact
          // inverse of P(rho,egas).  Recreating egas from pressure here would
          // project the conserved energy to a different value on every NR step.
          const Real rho = hydro_u(IDN,k,j,i);
          if (!std::isfinite(rho) || rho <= 0.0) {
            std::stringstream msg;
            msg << "### FATAL ERROR in FLD::LoadHydroVariables" << std::endl
                << "Invalid conserved density at gid=" << pmy_block->gid
                << " (k,j,i)=(" << k << "," << j << "," << i << ")"
                << " rho=" << rho;
            ATHENA_ERROR(msg);
          }
          const Real mx = hydro_u(IM1,k,j,i);
          const Real my = hydro_u(IM2,k,j,i);
          const Real mz = hydro_u(IM3,k,j,i);
          const Real kinetic = 0.5*(mx*mx + my*my + mz*mz)/rho;
          const Real magnetic = MagneticEnergyAt(pmy_block, k, j, i);
          const Real egas = hydro_u(IEN,k,j,i) - kinetic - magnetic;
          if (!std::isfinite(egas) || egas <= 0.0) {
            std::stringstream msg;
            msg << "### FATAL ERROR in FLD::LoadHydroVariables" << std::endl
                << "Invalid conserved gas energy at gid=" << pmy_block->gid
                << " (k,j,i)=(" << k << "," << j << "," << i << ")"
                << " rho=" << rho << " total_energy=" << hydro_u(IEN,k,j,i)
                << " kinetic_energy=" << kinetic
                << " magnetic_energy=" << magnetic << " gas_energy=" << egas;
            ATHENA_ERROR(msg);
          }
          fld_u_gas(k,j,i) = egas;
        } else {
          // Conserved ghost momentum is not guaranteed to be current.  Ghost
          // gas energy is needed only for boundary stencils and is reconstructed
          // from the synchronized primitive state.
          fld_u_gas(k,j,i) = pmy_block->peos->EgasFromRhoP(
              w(IDN,k,j,i), w(IPR,k,j,i));
        }
#else
        Real igm1 = 1.0/(pmy_block->peos->GetGamma() - 1.0);
        fld_u_gas(k,j,i) = igm1*w(IEN,k,j,i);
#endif
      }
    }
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void FLD::UpdateHydroVariables(AthenaArray<Real> &w,
//!               AthenaArray<Real> &hydro_u, const AthenaArray<Real> &fld_u)
//! \brief Update conserved variables from hydro variables
void FLD::UpdateHydroVariables(AthenaArray<Real> &w, AthenaArray<Real> &hydro_u,
                                const AthenaArray<Real> &fld_u_rad,
                                const AthenaArray<Real> &fld_u_gas) {
  int il = pmy_block->is - NGHOST, iu = pmy_block->ie + NGHOST;
  int jl = pmy_block->js, ju = pmy_block->je;
  int kl = pmy_block->ks, ku = pmy_block->ke;
  if (pmy_block->pmy_mesh->f2)
    jl -= NGHOST, ju += NGHOST;
  if (pmy_block->pmy_mesh->f3)
    kl -= NGHOST, ku += NGHOST;
  
  // The implicit solve changes internal energy, not momentum. Reconstruct
  // active-cell total energy from the new gas energy, conserved kinetic
  // energy, and cell-centered magnetic energy. This keeps u(IEN), w(IPR),
  // and the FLD gas cache consistent across a restart even if the old cache
  // and conserved state had drifted apart.
  // Ghost cells are still updated incrementally; their conserved momentum
  // need not be valid until the next boundary exchange.
  if (!only_rad) {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
        for (int i = il; i <= iu; ++i) {
#if GENERAL_EOS
          Real rho = w(IDN,k,j,i);
          Real egas_old = u_gas(k,j,i);
          Real pres_new = pmy_block->peos->PresFromRhoEg(rho, fld_u_gas(k,j,i));
          if (k >= pmy_block->ks && k <= pmy_block->ke &&
              j >= pmy_block->js && j <= pmy_block->je &&
              i >= pmy_block->is && i <= pmy_block->ie) {
            const Real rho_cons = std::max(hydro_u(IDN,k,j,i), static_cast<Real>(TINY_NUMBER));
            const Real mx = hydro_u(IM1,k,j,i);
            const Real my = hydro_u(IM2,k,j,i);
            const Real mz = hydro_u(IM3,k,j,i);
            const Real kinetic = 0.5*(mx*mx + my*my + mz*mz)/rho_cons;
            hydro_u(IEN,k,j,i) = fld_u_gas(k,j,i) + kinetic
                                + MagneticEnergyAt(pmy_block, k, j, i);
          } else {
            hydro_u(IEN,k,j,i) += (fld_u_gas(k,j,i) - egas_old);
          }
          w(IPR,k,j,i) = pres_new;
#else
          Real gm1 = pmy_block->peos->GetGamma() - 1.0;
          Real igm1 = 1.0/gm1;
          hydro_u(IEN,k,j,i) += (fld_u_gas(k,j,i) - igm1*w(IPR,k,j,i));
          w(IPR,k,j,i) = gm1*fld_u_gas(k,j,i);
#endif
        }
      }
    }
  }

  // Commit the new radiation and gas states only after the energy update has
  // consumed the old cached gas energy.
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
        if (!fixed_u_rad)
          u_rad(k,j,i) = fld_u_rad(k,j,i);
        u_gas(k,j,i) = fld_u_gas(k,j,i);
      }
    }
  }
  return;
}
