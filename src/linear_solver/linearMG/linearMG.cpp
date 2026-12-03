//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file linearMG.cpp
//! \brief create linear multigrid solver for general equations

// C headers

// C++ headers
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>    // sstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
#include <chrono>
#include <sys/resource.h>
#define LIS_USE_INSTALLED_CONFIG
#include <lis.h>
#endif

// Athena++ headers
#include "../../athena.hpp"
#include "../../athena_arrays.hpp"
#include "../../coordinates/coordinates.hpp"
#include "../../field/field.hpp"
#include "../../fld/fld.hpp"
#include "../../globals.hpp"
#include "../../hydro/hydro.hpp"
#include "../../linear_solver/linear_solver.hpp"
#include "../../linear_solver/schur_lis_adapter.hpp"
#include "../../linear_solver/schur_linear_system.hpp"
#include "../../linear_solver/schur_vector_ops.hpp"
#include "../../linear_solver/schur_stencil.hpp"
#include "../../mesh/mesh.hpp"
#include "../../nr_multigrid/NRFLD.hpp"
#include "../../parameter_input.hpp"
#include "../../task_list/linmg_task_list.hpp"
#include "../../utils/nrfld_prototype_flags.hpp"
#include "linearMG.hpp"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

#if defined(NRFLD_LIS_SERIAL) && defined(MPI_PARALLEL)
#error NRFLD_LIS_SERIAL is for the serial Athena++ experimental build only
#endif
#if defined(NRFLD_LIS_MPI) && !defined(MPI_PARALLEL)
#error NRFLD_LIS_MPI requires the MPI Athena++ experimental build
#endif

class MeshBlock;

namespace {
  AthenaArray<Real> *temp; // temporary data for the Jacobi iteration

inline int ActiveJ(const AthenaArray<Real> &a, int j) {
  return a.GetDim2() == 1 ? 0 : j;
}
inline int ActiveK(const AthenaArray<Real> &a, int k) {
  return a.GetDim3() == 1 ? 0 : k;
}

[[noreturn]] void LisConfigurationError(const std::string &message) {
  // Athena++'s constructor exception handler can return process status 0.
  // Make opt-in Lis configuration failures visible to MPI launchers and CI.
  std::cerr << message << std::endl;
  std::exit(EXIT_FAILURE);
}

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
[[noreturn]] void LisCallbackAbort(const char *reason) {
  // A callback failure on one rank cannot safely resume an MPI Krylov solve.
  // Abort the communicator so peers cannot wait in a different collective.
  std::cerr << "[LINEAR_LIS_CALLBACK_FATAL] rank=" << Globals::my_rank
            << " reason=" << reason << std::endl;
#ifdef NRFLD_LIS_MPI
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
  std::exit(EXIT_FAILURE);
}
#endif

Real RestrictFaceX1Minus(const AthenaArray<Real> &src, int v, int fi, int fj, int fk) {
  return 0.25*(src(v, fk,   fj,   fi) + src(v, fk,   fj+1, fi)
             + src(v, fk+1, fj,   fi) + src(v, fk+1, fj+1, fi));
}

Real RestrictFaceX1Plus(const AthenaArray<Real> &src, int v, int fi, int fj, int fk) {
  return 0.25*(src(v, fk,   fj,   fi+1) + src(v, fk,   fj+1, fi+1)
             + src(v, fk+1, fj,   fi+1) + src(v, fk+1, fj+1, fi+1));
}

Real RestrictFaceX2Minus(const AthenaArray<Real> &src, int v, int fi, int fj, int fk) {
  return 0.25*(src(v, fk,   fj, fi) + src(v, fk,   fj, fi+1)
             + src(v, fk+1, fj, fi) + src(v, fk+1, fj, fi+1));
}

Real RestrictFaceX2Plus(const AthenaArray<Real> &src, int v, int fi, int fj, int fk) {
  return 0.25*(src(v, fk,   fj+1, fi) + src(v, fk,   fj+1, fi+1)
             + src(v, fk+1, fj+1, fi) + src(v, fk+1, fj+1, fi+1));
}

Real RestrictFaceX3Minus(const AthenaArray<Real> &src, int v, int fi, int fj, int fk) {
  return 0.25*(src(v, fk, fj,   fi) + src(v, fk, fj,   fi+1)
             + src(v, fk, fj+1, fi) + src(v, fk, fj+1, fi+1));
}

Real RestrictFaceX3Plus(const AthenaArray<Real> &src, int v, int fi, int fj, int fk) {
  return 0.25*(src(v, fk+1, fj,   fi) + src(v, fk+1, fj,   fi+1)
             + src(v, fk+1, fj+1, fi) + src(v, fk+1, fj+1, fi+1));
}

int LinearMGMatrixCount(ParameterInput *pin) {
  const std::string coarse_operator = pin->GetOrAddString(
      "nrfld", "coarse_operator", "rediscretized");
  // The production Galerkin path uses volume-average restriction and
  // piecewise-constant prolongation.  R A_h P then preserves the seven-point
  // support exactly.  Keep the wider implementation available only behind an
  // explicitly experimental input value.
  return coarse_operator == "galerkin_27_experimental"
      ? linearSolver::GALERKIN_NMATRIX : linearSolver::NMATRIX;
}

inline Real ApplyMatrixRow(const AthenaArray<Real> &matrix,
                           const AthenaArray<Real> &u,
                           int k, int j, int i, int nmatrix) {
  Real value = 0.0;
  for (int n = 0; n < nmatrix; ++n) {
    value += matrix(n,k,j,i)*u(k + linearSolver::matrix_offset_k[n],
                               j + linearSolver::matrix_offset_j[n],
                               i + linearSolver::matrix_offset_i[n]);
  }
  return value;
}

inline Real ApplyMatrixOffDiagonal(const AthenaArray<Real> &matrix,
                                   const AthenaArray<Real> &u,
                                   int k, int j, int i, int nmatrix) {
  Real value = 0.0;
  for (int n = 1; n < nmatrix; ++n) {
    value += matrix(n,k,j,i)*u(k + linearSolver::matrix_offset_k[n],
                               j + linearSolver::matrix_offset_j[n],
                               i + linearSolver::matrix_offset_i[n]);
  }
  return value;
}
}

//----------------------------------------------------------------------------------------
//! \fn linearMGDriver::linearMGFLDDriver(Mesh *pm, ParameterInput *pin, NewtonRaphsonDriver *pnrd)
//! \brief linearMGDriver constructor

linearMGDriver::linearMGDriver(Mesh *pm, ParameterInput *pin, NewtonRaphsonDriver *pnrd)
    : MultigridDriver(pm, pm->LinearMGBoundaryFunction_,
                          pm->LinearMGCoeffBoundaryFunction_,
                          nullptr,
                          nullptr,
                          1, linearSolver::NCOEFF, LinearMGMatrixCount(pin), true),
      pnrd_(pnrd), cache_coefficient_hierarchy_(true),
      coefficient_hierarchy_cached_(false), npostsolve_smooth_(0),
      nsmoothing_only_sweeps_(256), direct_coarse_solve_(true),
      coarse_diagnostics_(false), coarse_direct_max_cells_(64),
      coarse_diagnostic_limit_(4), coarse_diagnostic_count_(0),
      coefficient_diagnostics_(false), coefficient_diagnostic_limit_(1),
      coefficient_diagnostic_count_(0),
      uniform_pcg_threshold_(1.0e-10), uniform_pcg_max_iterations_(10000),
      fgmres_threshold_(1.0e-8), fgmres_restart_(20),
      fgmres_max_iterations_(200), fgmres_mg_vcycles_(1),
      galerkin_coarse_operator_(false), experimental_27_point_galerkin_(false) {
  eps_ = pin->GetOrAddReal("nrfld", "threshold", -1.0);
  niter_ = pin->GetOrAddInteger("nrfld", "niteration", -1);
  max_vcycles_ = pin->GetOrAddInteger("nrfld", "linear_max_vcycles", 100);
  divergence_patience_ = pin->GetOrAddInteger(
      "nrfld", "linear_divergence_patience", 1);
  max_transient_growth_ = pin->GetOrAddReal(
      "nrfld", "linear_max_transient_growth", 2.0);
  ffas_ = pin->GetOrAddBoolean("nrfld", "fas", ffas_);
  omega_ = pin->GetOrAddReal("nrfld", "omega", 1.0);
  fsteady_ = pin->GetOrAddBoolean("nrfld", "steady", false);
  npresmooth_ = pin->GetOrAddReal("nrfld", "npresmooth", 2);
  npostsmooth_ = pin->GetOrAddReal("nrfld", "npostsmooth", 2);
  fshowdef_ = pin->GetOrAddBoolean("nrfld", "show_defect", fshowdef_);
  stage_diagnostics_ = pin->GetOrAddInteger(
      "nrfld", "diagnostic_verbosity", 0) >= 1;
  smoothing_only_ = pin->GetOrAddBoolean("nrfld", "smoothing_only", false);
  residual_minimizing_prolongation_ = pin->GetOrAddBoolean(
      "nrfld", "residual_minimizing_prolongation", false);
  const bool legacy_uniform_pcg = pin->GetOrAddBoolean("nrfld", "uniform_pcg", false);
  uniform_pcg_threshold_ = pin->GetOrAddReal(
      "nrfld", "uniform_pcg_threshold", 1.0e-10);
  uniform_pcg_max_iterations_ = pin->GetOrAddInteger(
      "nrfld", "uniform_pcg_max_iterations", 10000);
  const bool explicit_linear_solver =
      pin->DoesParameterExist("nrfld", "linear_solver") != 0;
  // The built-in FGMRES/MG pair is the supported Schur default. Lis remains
  // opt-in; direct MG is still available with linear_solver=mg.
  std::string linear_solver = pin->GetOrAddString("nrfld", "linear_solver", "fgmres");
  std::transform(linear_solver.begin(), linear_solver.end(), linear_solver.begin(),
                 ::tolower);
  if (legacy_uniform_pcg && explicit_linear_solver
      && linear_solver != "mg" && linear_solver != "uniform_pcg") {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "nrfld/uniform_pcg=true conflicts with nrfld/linear_solver="
        << linear_solver << "." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (legacy_uniform_pcg) linear_solver = "uniform_pcg";
  const bool has_common_preconditioner =
      pin->DoesParameterExist("nrfld", "linear_preconditioner") != 0;
  const std::string common_preconditioner = has_common_preconditioner
      ? pin->GetString("nrfld", "linear_preconditioner") : "";
  std::unique_ptr<SchurPreconditioner> preconditioner;
  if (linear_solver == "fgmres" || linear_solver == "bicgstab") {
    const bool low_dimension = pm->mesh_size.nx2 == 1 || pm->mesh_size.nx3 == 1;
    const std::string native_preconditioner = has_common_preconditioner
        ? common_preconditioner
        : (linear_solver == "fgmres" && !low_dimension ? "mg_vcycle" : "jacobi");
    try {
      preconditioner = MakeSchurPreconditioner(native_preconditioner);
    } catch (const std::invalid_argument &e) {
      throw std::runtime_error(e.what());
    }
    if (!preconditioner->SupportsNativeKrylov()) {
      throw std::runtime_error(
          "nrfld/linear_preconditioner is unavailable for native Krylov.");
    }
    if (linear_solver == "bicgstab" && preconditioner->RequiresMultigrid())
      throw std::runtime_error(
          "native BiCGSTAB requires a fixed preconditioner: none or jacobi.");
  }
  if (linear_solver == "lis_user") {
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
    const bool has_legacy_lis_preconditioner =
        pin->DoesParameterExist("nrfld", "lis_preconditioner") != 0;
    lis_matrix_format_ = pin->GetOrAddString("nrfld", "lis_matrix_format", "user");
    lis_method_ = pin->GetOrAddString("nrfld", "lis_method", "fgmres");
    lis_preconditioner_ = pin->GetOrAddString("nrfld", "lis_preconditioner", "mg_vcycle");
    if (has_common_preconditioner && has_legacy_lis_preconditioner
        && common_preconditioner != lis_preconditioner_)
      LisConfigurationError("nrfld/linear_preconditioner conflicts with "
                            "nrfld/lis_preconditioner.");
    if (has_common_preconditioner) lis_preconditioner_ = common_preconditioner;
    try {
      preconditioner = MakeSchurLisPreconditioner(lis_preconditioner_);
    } catch (const std::invalid_argument &e) {
      LisConfigurationError(e.what());
    }
    lis_allow_static_amr_ = pin->GetOrAddBoolean(
        "nrfld", "lis_allow_static_amr", false);
    lis_allow_adaptive_amr_ = pin->GetOrAddBoolean(
        "nrfld", "lis_allow_adaptive_amr", false);
    lis_allow_fixed_mg_bicgstab_ = pin->GetOrAddBoolean(
        "nrfld", "lis_allow_fixed_mg_bicgstab", false);
    lis_allow_fixed_mg_gmres_ = pin->GetOrAddBoolean(
        "nrfld", "lis_allow_fixed_mg_gmres", false);
    const std::vector<std::string> lis_methods = {
        "gmres", "fgmres", "bicgstab", "cgs", "bicgstabl", "gpbicg",
        "tfqmr", "bicgsafe", "idr1", "idrs", "orthomin"};
    if (std::find(lis_methods.begin(), lis_methods.end(), lis_method_)
            == lis_methods.end()
        || (lis_matrix_format_ != "user" && lis_matrix_format_ != "csr")
        || !SchurLisSupportsPreconditioner(preconditioner->Name(),lis_matrix_format_)) {
      std::stringstream msg;
      msg << "nrfld/lis_method must be one of gmres, fgmres, bicgstab, cgs, "
          << "bicgstabl, gpbicg, tfqmr, bicgsafe, idr1, idrs, orthomin; "
          << "lis_matrix_format=user permits none/jacobi/mg_vcycle; "
          << "lis_matrix_format=csr permits "
          << "none/jacobi/ilu/ilut/iluc/ssor/saamg.";
      LisConfigurationError(msg.str());
    }
#ifndef USE_SAAMG
    if (lis_preconditioner_ == "saamg") LisConfigurationError(
        "Lis SA-AMG requires a Lis build with USE_SAAMG=1; "
        "an inactive identity fallback is not a valid comparison.");
#endif
    // Standard BiCGSTAB assumes a fixed linear preconditioner.  The MG
    // callback resets its state and applies a fixed number of V-cycles, but
    // FAS, residual-dependent prolongation, and AMR limiters can violate that
    // assumption.  On multilevel meshes the tiny direct coarse solve also
    // showed a measurable residual gap; the legacy coarse smoother did not.
    // Keep this narrower path explicitly experimental.
    const std::string correction_prolongation = pin->GetOrAddString(
        "nrfld", "amr_correction_prolongation", "minmod");
    const std::string coarse_solver = pin->GetOrAddString(
        "nrfld", "coarse_solver", "direct");
    const bool fixed_mg_krylov =
        ((lis_method_ == "bicgstab" && lis_allow_fixed_mg_bicgstab_)
         || (lis_method_ == "gmres" && lis_allow_fixed_mg_gmres_))
        && !ffas_
        && !residual_minimizing_prolongation_
        && (!pmy_mesh_->multilevel
            || (correction_prolongation == "constant"
                && coarse_solver == "legacy"));
    if (preconditioner->RequiresMultigrid() && lis_method_ != "fgmres"
        && !fixed_mg_krylov) {
      std::stringstream msg;
      msg << "Lis mg_vcycle requires fgmres, or bicgstab/gmres with the "
          << "matching lis_allow_fixed_mg_* flag=true, fas=false, "
          << "residual_minimizing_prolongation=false, and constant "
          << "AMR correction prolongation and coarse_solver=legacy "
          << "on multilevel meshes.";
      LisConfigurationError(msg.str());
    }
#else
    std::stringstream msg;
    msg << "nrfld/linear_solver=lis_user requires an opt-in NRFLD_LIS_SERIAL "
        << "or NRFLD_LIS_MPI build.";
    LisConfigurationError(msg.str());
#endif
  } else if (linear_solver != "mg" && linear_solver != "fgmres"
             && linear_solver != "bicgstab"
             && linear_solver != "uniform_pcg") {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "nrfld/linear_solver must be mg, fgmres, bicgstab, uniform_pcg, "
           "or lis_user." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (has_common_preconditioner && linear_solver != "fgmres"
      && linear_solver != "bicgstab"
      && linear_solver != "lis_user") {
    throw std::runtime_error(
        "nrfld/linear_preconditioner applies to native Krylov or Lis only.");
  }
  solver_ = MakeSchurLinearSolver(linear_solver,std::move(preconditioner));
  if (NeedsMultigridStorage()
      && (pm->mesh_size.nx2 == 1 || pm->mesh_size.nx3 == 1)) {
    std::cerr << "NR-FLD multigrid requires 3D; choose a solver and "
                 "preconditioner that do not use MG for 1D or 2D."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  fgmres_threshold_ = pin->GetOrAddReal("nrfld", "fgmres_threshold", 1.0e-8);
  fgmres_roundoff_cap_ = pin->GetOrAddReal("nrfld", "fgmres_roundoff_cap", 0.0);
  fgmres_precision_floor_factor_ = pin->GetOrAddReal(
      "nrfld", "fgmres_precision_floor_factor", 0.0);
  fgmres_flux_form_matvec_ = pin->GetOrAddBoolean(
      "nrfld", "fgmres_flux_form_matvec", false);
  if (!std::isfinite(fgmres_precision_floor_factor_)
      || fgmres_precision_floor_factor_ < 0.0) {
    std::stringstream msg;
    msg << "nrfld/fgmres_precision_floor_factor must be finite and nonnegative.";
    ATHENA_ERROR(msg);
  }
  fgmres_restart_ = pin->GetOrAddInteger("nrfld", "fgmres_restart", 20);
  fgmres_max_iterations_ = pin->GetOrAddInteger(
      "nrfld", "fgmres_max_iterations", 200);
  fgmres_mg_vcycles_ = pin->GetOrAddInteger("nrfld", "fgmres_mg_vcycles", 1);
  fgmres_linearity_check_ = pin->GetOrAddBoolean(
      "nrfld", "fgmres_linearity_check", false);
  fgmres_linearity_check_each_solve_ = pin->GetOrAddBoolean(
      "nrfld", "fgmres_linearity_check_each_solve", false);
  fgmres_backward_error_diagnostics_ = pin->GetOrAddBoolean(
      "nrfld", "fgmres_backward_error_diagnostics", false);
  fgmres_compact_basis_ = pin->GetOrAddBoolean(
      "nrfld", "fgmres_compact_basis", true);
  fgmres_reuse_basis_ = pin->GetOrAddBoolean(
      "nrfld", "fgmres_reuse_basis", true);
  fgmres_batched_reductions_ = pin->GetOrAddBoolean(
      "nrfld", "fgmres_batched_reductions", true);
  const std::string coarse_operator = pin->GetString("nrfld", "coarse_operator");
  if (coarse_operator == "rediscretized") {
    galerkin_coarse_operator_ = false;
  } else if (coarse_operator == "galerkin") {
    galerkin_coarse_operator_ = true;
  } else if (coarse_operator == "galerkin_27_experimental") {
    galerkin_coarse_operator_ = true;
    experimental_27_point_galerkin_ = true;
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "nrfld/coarse_operator must be rediscretized, galerkin, or "
        << "galerkin_27_experimental." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (!(uniform_pcg_threshold_ > 0.0)
      || !std::isfinite(uniform_pcg_threshold_)
      || uniform_pcg_max_iterations_ <= 0
      || !(fgmres_threshold_ > 0.0) || !std::isfinite(fgmres_threshold_)
      || !std::isfinite(fgmres_roundoff_cap_) || fgmres_roundoff_cap_ < 0.0
      || (fgmres_roundoff_cap_ > 0.0
          && (fgmres_roundoff_cap_ < fgmres_threshold_
              || fgmres_roundoff_cap_ > 10.0*fgmres_threshold_))
      || fgmres_restart_ <= 0 || fgmres_max_iterations_ <= 0
      || fgmres_mg_vcycles_ <= 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "Krylov thresholds must be finite and positive, and iteration, "
        << "restart, and MG V-cycle counts must be positive. The opt-in "
        << "roundoff cap must lie in [target, 10*target]." << std::endl;
    ATHENA_ERROR(msg);
  }
  cache_coefficient_hierarchy_ =
      pin->GetOrAddBoolean("nrfld", "cache_coefficient_hierarchy", true);
  relative_defect_ = true;
  coarse_corr_scale_ = pin->GetOrAddReal("nrfld", "coarse_correction_scale", 1.0);
  stage_diagnostic_reference_scale_ = coarse_corr_scale_;
  npostsolve_smooth_ = pin->GetOrAddInteger(
      "nrfld", "post_mg_smooth", pm->multilevel ? 16 : 0);
  nsmoothing_only_sweeps_ = pin->GetOrAddInteger(
      "nrfld", "smoothing_only_sweeps", 256);
  const std::string coarse_solver = pin->GetOrAddString(
      "nrfld", "coarse_solver", "direct");
  if (coarse_solver == "direct") {
    direct_coarse_solve_ = true;
  } else if (coarse_solver == "legacy") {
    direct_coarse_solve_ = false;
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "nrfld/coarse_solver must be direct or legacy." << std::endl;
    ATHENA_ERROR(msg);
  }
  coarse_direct_max_cells_ = pin->GetOrAddInteger(
      "nrfld", "coarse_direct_max_cells", 64);
  coarse_diagnostics_ = pin->GetOrAddBoolean(
      "nrfld", "coarse_diagnostics", false);
  coarse_diagnostic_limit_ = pin->GetOrAddInteger(
      "nrfld", "coarse_diagnostic_limit", 4);
  coefficient_diagnostics_ = pin->GetOrAddBoolean(
      "nrfld", "coefficient_diagnostics", false);
  handoff_diagnostics_ = pin->GetOrAddBoolean("nrfld", "handoff_diagnostics", false);
  handoff_diagnostic_limit_ = pin->GetOrAddInteger("nrfld", "handoff_diagnostic_limit", 4);
  if (handoff_diagnostic_limit_ < 0) {
    std::stringstream msg;
    msg << "handoff_diagnostic_limit must be non-negative.";
    ATHENA_ERROR(msg);
  }
  coefficient_diagnostic_limit_ = pin->GetOrAddInteger(
      "nrfld", "coefficient_diagnostic_limit", 1);
  if (coarse_direct_max_cells_ <= 0 || coarse_diagnostic_limit_ < 0
      || coefficient_diagnostic_limit_ < 0 || divergence_patience_ <= 0
      || max_transient_growth_ < 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "coarse_direct_max_cells and linear_divergence_patience must be positive, "
        << "diagnostic limits must be non-negative, and "
        << "linear_max_transient_growth must be >= 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (nsmoothing_only_sweeps_ <= 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "The nrfld/smoothing_only_sweeps parameter must be positive." << std::endl;
    ATHENA_ERROR(msg);
  }
  std::string smoother = pin->GetOrAddString("nrfld", "smoother", "jacobi-rb");
  symmetric_rb_ = pin->GetOrAddBoolean("nrfld", "symmetric_rb_sweeps", false);
  // Smooth() applies coffset_ itself. Opt in while comparing octet/root and
  // MeshBlock color policies; retain the historical default until validated.
  consistent_rb_colors_ = pin->GetOrAddBoolean("nrfld", "consistent_rb_colors", false);
  if (smoother == "jacobi-rb") {
    fsmoother_ = 1;
    redblack_ = true;
  } else if (smoother == "jacobi-double") {
    fsmoother_ = 0;
    redblack_ = true;
  } else { // jacobi
    fsmoother_ = 0;
    redblack_ = false;
  }
  std::string prol = pin->GetOrAddString("nrfld", "prolongation", "trilinear");
  if (prol == "tricubic")
    fprolongation_ = 1;
  else if (prol == "constant" || prol == "inject")
    fprolongation_ = 2;
  if (galerkin_coarse_operator_ && !experimental_27_point_galerkin_
      && fprolongation_ != 2) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "nrfld/coarse_operator=galerkin requires "
        << "nrfld/prolongation=constant.  The existing volume-average restriction "
        << "is the scaled transpose of constant prolongation; trilinear/tricubic "
        << "would form a non-variational transfer pair and is not stable for the "
        << "strong-diffusion RSG operator." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (experimental_27_point_galerkin_ && fprolongation_ == 1) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "nrfld/coarse_operator=galerkin_27_experimental supports trilinear "
        << "or constant prolongation, not tricubic.  Its retained RAP builder "
        << "contains trilinear weights only." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (galerkin_coarse_operator_ && pm->multilevel) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "The Galerkin hierarchy currently supports uniform MeshBlock "
        << "topology only; AMR/SMR remains outside WOR-53." << std::endl;
    ATHENA_ERROR(msg);
  }

  std::string m = pin->GetOrAddString("nrfld", "mgmode", "none");
  std::transform(m.begin(), m.end(), m.begin(), ::tolower);
  if (m == "fmg") {
    mode_ = 0;
  } else if (m == "mgi") {
    mode_ = 1; // Iterative
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGFLDDriver::linearMGFLDDriver" << std::endl
        << "The \"mgmode\" parameter in the <nrfld> block is invalid." << std::endl
        << "FMG: Full Multigrid + Multigrid iteration (default)" << std::endl
        << "MGI: Multigrid Iteration" << std::endl;
    ATHENA_ERROR(msg);
  }
  if (eps_ < 0.0 && niter_ < 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGFLDDriver::linearMGFLDDriver" << std::endl
        << "Either \"threshold\" or \"niteration\" parameter must be set "
        << "in the <nrfld> block." << std::endl
        << "Set \"threshold = 0.0\" without \"niteration\" for automatic "
        << "convergence control," << std::endl
        << "or set \"threshold = 0.0\" together with \"niteration\" to use "
        << "a fixed number of V-cycles." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (max_vcycles_ <= 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGFLDDriver::linearMGFLDDriver" << std::endl
        << "The nrfld/linear_max_vcycles parameter must be positive." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (Globals::my_rank == 0) {
    std::cout << "[LINEAR_MG_CONFIG] threshold=" << eps_
              << " max_vcycles=" << max_vcycles_
              << " divergence_patience=" << divergence_patience_
              << " max_transient_growth=" << max_transient_growth_
              << " solver=" << linear_solver
              << " hierarchy_required="
              << (solver_->RequiresMultigrid()
                  || coefficient_diagnostics_ || handoff_diagnostics_)
              << " coarse_operator=" << coarse_operator << std::endl;
    if (linear_solver == "fgmres") {
      std::cout << "[LINEAR_FGMRES_CONFIG] restart=" << fgmres_restart_
                << " max_iterations=" << fgmres_max_iterations_
                << " preconditioner=" << solver_->Preconditioner()->Name()
                << " mg_vcycles=" << fgmres_mg_vcycles_
                << " compact=" << fgmres_compact_basis_
                << " reuse=" << fgmres_reuse_basis_
                << " batched_reductions=" << fgmres_batched_reductions_
                << std::endl;
    }
    if (experimental_27_point_galerkin_) {
      std::cout << "[LINEAR_MG_EXPERIMENTAL] 27-point RAP storage/transfer path; "
                << "not the validated RSG production configuration." << std::endl;
    }
  }
  // The linear solve acts on Newton corrections, so its physical boundary
  // condition need not be the same type as the full-state hydro/NR boundary.
  // In particular, a prescribed FLD flux has a homogeneous zero-gradient
  // correction.  Honor the dedicated input values instead of silently
  // replacing every non-periodic boundary with a zero-value correction.
  mg_mesh_bcs_[inner_x1] = GetMGBoundaryFlag(
      pin->GetString("mesh", "ix1_bc") == "periodic" ? "periodic" :
      pin->GetOrAddString("nrfld", "linearMG_ix1_bc", "zerofixed"));
  mg_mesh_bcs_[outer_x1] = GetMGBoundaryFlag(
      pin->GetString("mesh", "ox1_bc") == "periodic" ? "periodic" :
      pin->GetOrAddString("nrfld", "linearMG_ox1_bc", "zerofixed"));
  mg_mesh_bcs_[inner_x2] = GetMGBoundaryFlag(
      pin->GetString("mesh", "ix2_bc") == "periodic" ? "periodic" :
      pin->GetOrAddString("nrfld", "linearMG_ix2_bc", "zerofixed"));
  mg_mesh_bcs_[outer_x2] = GetMGBoundaryFlag(
      pin->GetString("mesh", "ox2_bc") == "periodic" ? "periodic" :
      pin->GetOrAddString("nrfld", "linearMG_ox2_bc", "zerofixed"));
  mg_mesh_bcs_[inner_x3] = GetMGBoundaryFlag(
      pin->GetString("mesh", "ix3_bc") == "periodic" ? "periodic" :
      pin->GetOrAddString("nrfld", "linearMG_ix3_bc", "zerofixed"));
  mg_mesh_bcs_[outer_x3] = GetMGBoundaryFlag(
      pin->GetString("mesh", "ox3_bc") == "periodic" ? "periodic" :
      pin->GetOrAddString("nrfld", "linearMG_ox3_bc", "zerofixed"));

  bool has_physical_boundary = false;
  for (int face = 0; face < 6; ++face) {
    const BoundaryFlag flag = mg_mesh_bcs_[face];
    has_physical_boundary |= flag != BoundaryFlag::block
                          && flag != BoundaryFlag::periodic;
  }
  const bool galerkin_zero_physical_boundaries = pin->GetOrAddBoolean(
      "nrfld", "galerkin_zero_physical_boundaries", false);
  if (galerkin_coarse_operator_ && has_physical_boundary
      && !galerkin_zero_physical_boundaries) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::linearMGDriver" << std::endl
        << "The current Galerkin boundary elimination requires zero correction "
        << "values in physical ghost-cell centres.  Set "
        << "nrfld/galerkin_zero_physical_boundaries=true only when every enrolled "
        << "non-periodic linear-MG boundary callback enforces that condition."
        << std::endl;
    ATHENA_ERROR(msg);
  }

  if (NeedsMultigridStorage()) CheckBoundaryFunctions();
  fsubtract_average_ = false; // override the subtract average flag

  mgtlist_ = NeedsMultigridStorage() ? new MultigridTaskList(this) : nullptr;

  // Allocate the root multigrid only for a solver or diagnostic that uses it.
  mgroot_ = NeedsMultigridStorage()
      ? new linearMG(this, nullptr, pin, nullptr) : nullptr;

  linmgtlist_ = new LinearMGBoundaryTaskList(pin, pm);

  int nth = 1;
#ifdef OPENMP_PARALLEL
  nth = omp_get_max_threads();
#endif
  temp = NeedsMultigridStorage() ? new AthenaArray<Real>[nth] : nullptr;
  if (NeedsMultigridStorage()) {
    int nx = std::max(pmy_mesh_->block_size.nx1, pmy_mesh_->nrbx1) + 2*mgroot_->ngh_;
    int ny = std::max(pmy_mesh_->block_size.nx2, pmy_mesh_->nrbx2) + 2*mgroot_->ngh_;
    int nz = std::max(pmy_mesh_->block_size.nx3, pmy_mesh_->nrbx3) + 2*mgroot_->ngh_;
    for (int n = 0; n < nth; ++n)
      temp[n].NewAthenaArray(nz, ny, nx);
  }
}


//----------------------------------------------------------------------------------------
//! \brief Restrict the FLD stencil coefficients while preserving their geometry

void linearMGDriver::RestrictCoefficientCell(AthenaArray<Real> &dst,
                                             const AthenaArray<Real> &src,
                                             int ck, int cj, int ci,
                                             int fk, int fj, int fi) {
  const Real dxm_f = RestrictFaceX1Minus(src, linearSolver::DXMF, fi, fj, fk);
  const Real dxp_f = RestrictFaceX1Plus(src, linearSolver::DXPF, fi, fj, fk);
  const Real dym_f = RestrictFaceX2Minus(src, linearSolver::DYMF, fi, fj, fk);
  const Real dyp_f = RestrictFaceX2Plus(src, linearSolver::DYPF, fi, fj, fk);
  const Real dzm_f = RestrictFaceX3Minus(src, linearSolver::DZMF, fi, fj, fk);
  const Real dzp_f = RestrictFaceX3Plus(src, linearSolver::DZPF, fi, fj, fk);

  dst(linearSolver::DXMF, ck, cj, ci) = dxm_f;
  dst(linearSolver::DXPF, ck, cj, ci) = dxp_f;
  dst(linearSolver::DYMF, ck, cj, ci) = dym_f;
  dst(linearSolver::DYPF, ck, cj, ci) = dyp_f;
  dst(linearSolver::DZMF, ck, cj, ci) = dzm_f;
  dst(linearSolver::DZPF, ck, cj, ci) = dzp_f;
  // The diffusion off-diagonals are negative. Rebuild the diagonal so each
  // coarse diffusion row retains a zero row sum.
  dst(linearSolver::DCCF, ck, cj, ci) =
      -(dxm_f + dxp_f + dym_f + dyp_f + dzm_f + dzp_f);

  // These off-diagonals discretize q*v.grad(E) and scale as 1/dx.  A coarse
  // cell has twice the spacing, so its restricted coefficient is halved.
  dst(linearSolver::DXMS, ck, cj, ci) =
      0.5*RestrictFaceX1Minus(src, linearSolver::DXMS, fi, fj, fk);
  dst(linearSolver::DXPS, ck, cj, ci) =
      0.5*RestrictFaceX1Plus(src, linearSolver::DXPS, fi, fj, fk);
  dst(linearSolver::DYMS, ck, cj, ci) =
      0.5*RestrictFaceX2Minus(src, linearSolver::DYMS, fi, fj, fk);
  dst(linearSolver::DYPS, ck, cj, ci) =
      0.5*RestrictFaceX2Plus(src, linearSolver::DYPS, fi, fj, fk);
  dst(linearSolver::DZMS, ck, cj, ci) =
      0.5*RestrictFaceX3Minus(src, linearSolver::DZMS, fi, fj, fk);
  dst(linearSolver::DZPS, ck, cj, ci) =
      0.5*RestrictFaceX3Plus(src, linearSolver::DZPS, fi, fj, fk);

  // DCCS contains both the local matter-radiation Schur diagonal and the
  // center part of q*v.grad(E).  The latter is minus the sum of the six *S
  // off-diagonals, and must scale as 1/dx just like those off-diagonals.
  // Restricting the combined DCCS as a cell scalar would leave its drift
  // contribution unscaled while halving the face contributions above.  That
  // destroys the drift row sum and creates a spurious coarse-grid reaction
  // term which compounds on deep AMR hierarchies.  Separate the local part
  // on the fine grid, restrict it, then rebuild the coarse center drift from
  // the restricted faces.
  Real local_diagonal = RestrictOne(src, linearSolver::DCCS, fi, fj, fk);
  local_diagonal += RestrictOne(src, linearSolver::DXMS, fi, fj, fk)
                  + RestrictOne(src, linearSolver::DXPS, fi, fj, fk)
                  + RestrictOne(src, linearSolver::DYMS, fi, fj, fk)
                  + RestrictOne(src, linearSolver::DYPS, fi, fj, fk)
                  + RestrictOne(src, linearSolver::DZMS, fi, fj, fk)
                  + RestrictOne(src, linearSolver::DZPS, fi, fj, fk);
  const Real coarse_drift_offdiag =
      dst(linearSolver::DXMS, ck, cj, ci) + dst(linearSolver::DXPS, ck, cj, ci)
    + dst(linearSolver::DYMS, ck, cj, ci) + dst(linearSolver::DYPS, ck, cj, ci)
    + dst(linearSolver::DZMS, ck, cj, ci) + dst(linearSolver::DZPS, ck, cj, ci);
  dst(linearSolver::DCCS, ck, cj, ci) = local_diagonal - coarse_drift_offdiag;
}


//----------------------------------------------------------------------------------------
//! \fn void linearMGDriver::SolveCoarsestGrid()
//! \brief Solve the small root-grid system directly, including boundary aliases.
//!
//! A one-cell periodic diffusion grid is a particularly important case.  All six
//! stencil neighbors refer to the center unknown, so the diffusion row sum cancels.
//! Treating those neighbors as lagged Jacobi values instead gives a convergence factor
//! arbitrarily close to one in diffusion-dominated NR-FLD systems.  Probing the actual
//! boundary-aware operator also handles two-cell periodic aliases without special cases.
void linearMGDriver::SolveCoarsestGrid() {
  if (!direct_coarse_solve_ || ffas_) {
    MultigridDriver::SolveCoarsestGrid();
    return;
  }

  linearMG *root = static_cast<linearMG*>(mgroot_);
  const int lev = root->current_level_;
  const int ll = root->nlevel_ - 1 - lev;
  const int nx = root->size_.nx1 >> ll;
  const int ny = root->size_.nx2 >> ll;
  const int nz = root->size_.nx3 >> ll;
  const int ncells = nx*ny*nz;
  if (ncells > coarse_direct_max_cells_) {
    MultigridDriver::SolveCoarsestGrid();
    return;
  }

  const int ngh = root->ngh_;
  AthenaArray<Real> &u = root->u_[lev];
  const AthenaArray<Real> &src = root->src_[lev];
  const AthenaArray<Real> &matrix = root->matrix_[lev];
  std::vector<Real> a(static_cast<std::size_t>(ncells)*ncells, 0.0);
  std::vector<Real> affine(ncells), original(static_cast<std::size_t>(nvar_)*ncells);
  std::vector<Real> rhs(ncells), x(ncells);

  auto index = [nx, ny](int k, int j, int i) {
    return (k*ny + j)*nx + i;
  };
  auto apply_row = [&](int k, int j, int i, int v) {
    const int kk = ngh + k, jj = ngh + j, ii = ngh + i;
    Real value = 0.0;
    for (int n = 0; n < nmatrix_; ++n) {
      value += matrix(n,kk,jj,ii)*u(v,kk + linearSolver::matrix_offset_k[n],
                                      jj + linearSolver::matrix_offset_j[n],
                                      ii + linearSolver::matrix_offset_i[n]);
    }
    return value;
  };

  for (int v = 0; v < nvar_; ++v)
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          original[static_cast<std::size_t>(v)*ncells + index(k,j,i)]
              = u(v,ngh+k,ngh+j,ngh+i);

  // Probe columns of the true coarse operator.  Subtract the zero-state response so
  // that affine physical boundary data are moved to the right-hand side.  This also
  // handles multiple periodic ghosts identifying the same unknown on one- and
  // two-cell grids without special cases.
  u.ZeroClear();
  root->pmgbval->ApplyPhysicalBoundaries(0, false);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i)
        affine[index(k,j,i)] = apply_row(k,j,i,0);
  for (int col = 0; col < ncells; ++col) {
    u.ZeroClear();
    const int ci = col % nx;
    const int cj = (col/nx) % ny;
    const int ck = col/(nx*ny);
    u(0,ngh+ck,ngh+cj,ngh+ci) = 1.0;
    root->pmgbval->ApplyPhysicalBoundaries(0, false);
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          a[static_cast<std::size_t>(index(k,j,i))*ncells + col]
              = apply_row(k,j,i,0) - affine[index(k,j,i)];
  }

  const bool print_diag = coarse_diagnostics_
                       && coarse_diagnostic_count_ < coarse_diagnostic_limit_
                       && Globals::my_rank == 0;
  if (print_diag) {
    Real amin = std::numeric_limits<Real>::max();
    Real amax = 0.0;
    for (int row = 0; row < ncells; ++row) {
      const Real diagonal = std::abs(a[static_cast<std::size_t>(row)*ncells + row]);
      amin = std::min(amin, diagonal);
      amax = std::max(amax, diagonal);
    }
    std::cout << "[NRFLD coarse] cells=" << nx << "x" << ny << "x" << nz
              << " direct=1 diag_min=" << amin << " diag_max=" << amax;
    if (ncells == 1) {
      const int q = ngh;
      const Real split_diag = matrix(linearSolver::CCC,q,q,q);
      const Real effective_diag = a[0];
      const Real jacobi_factor = std::abs(1.0 - omega_*effective_diag/split_diag);
      std::cout << " split_diag=" << split_diag
                << " effective_diag=" << effective_diag
                << " predicted_legacy_factor=" << jacobi_factor;
    }
    std::cout << std::endl;
    ++coarse_diagnostic_count_;
  }

  // Partial-pivoted Gaussian elimination.  The matrix is shared by all scalar
  // components, so factor and solve a copy for each component; ncells is deliberately
  // capped at a small value and this path is negligible compared with a fine-grid V-cycle.
  for (int v = 0; v < nvar_; ++v) {
    std::vector<Real> work = a;
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          rhs[index(k,j,i)] = src(v,ngh+k,ngh+j,ngh+i) - affine[index(k,j,i)];

    for (int p = 0; p < ncells; ++p) {
      int pivot = p;
      Real pivot_abs = std::abs(work[static_cast<std::size_t>(p)*ncells + p]);
      for (int row = p + 1; row < ncells; ++row) {
        const Real candidate = std::abs(work[static_cast<std::size_t>(row)*ncells + p]);
        if (candidate > pivot_abs) {
          pivot = row;
          pivot_abs = candidate;
        }
      }
      Real row_scale = 0.0;
      for (int col = p; col < ncells; ++col)
        row_scale = std::max(row_scale,
            std::abs(work[static_cast<std::size_t>(pivot)*ncells + col]));
      if (!std::isfinite(pivot_abs) || !(row_scale > 0.0)
          || !(pivot_abs > std::numeric_limits<Real>::epsilon()*row_scale)) {
        if (Globals::my_rank == 0)
          std::cout << "### Warning in linearMGDriver::SolveCoarsestGrid\n"
                    << "Direct coarse matrix is singular; using legacy smoother."
                    << std::endl;
        for (int vv = 0; vv < nvar_; ++vv)
          for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
              for (int i = 0; i < nx; ++i)
                u(vv,ngh+k,ngh+j,ngh+i) =
                    original[static_cast<std::size_t>(vv)*ncells + index(k,j,i)];
        root->pmgbval->ApplyPhysicalBoundaries(0, false);
        MultigridDriver::SolveCoarsestGrid();
        return;
      }
      if (pivot != p) {
        for (int col = p; col < ncells; ++col)
          std::swap(work[static_cast<std::size_t>(p)*ncells + col],
                    work[static_cast<std::size_t>(pivot)*ncells + col]);
        std::swap(rhs[p], rhs[pivot]);
      }
      const Real diag = work[static_cast<std::size_t>(p)*ncells + p];
      for (int row = p + 1; row < ncells; ++row) {
        const Real factor = work[static_cast<std::size_t>(row)*ncells + p]/diag;
        work[static_cast<std::size_t>(row)*ncells + p] = 0.0;
        for (int col = p + 1; col < ncells; ++col)
          work[static_cast<std::size_t>(row)*ncells + col]
              -= factor*work[static_cast<std::size_t>(p)*ncells + col];
        rhs[row] -= factor*rhs[p];
      }
    }
    for (int row = ncells - 1; row >= 0; --row) {
      Real value = rhs[row];
      for (int col = row + 1; col < ncells; ++col)
        value -= work[static_cast<std::size_t>(row)*ncells + col]*x[col];
      x[row] = value/work[static_cast<std::size_t>(row)*ncells + row];
    }
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          u(v,ngh+k,ngh+j,ngh+i) = x[index(k,j,i)];
  }
  root->pmgbval->ApplyPhysicalBoundaries(0, false);
}


//----------------------------------------------------------------------------------------
//! \fn linearMGDriver::~linearMGDriver()
//! \brief linearMGDriver destructor

linearMGDriver::~linearMGDriver() {
  const bool trace_dtor = (std::getenv("ATHENA_TRACE_DTOR") != nullptr);
  if (trace_dtor) std::cout << "[DTOR] linearMGDriver delete linmgtlist_" << std::endl;
  delete linmgtlist_;
  if (trace_dtor) std::cout << "[DTOR] linearMGDriver delete mgroot_" << std::endl;
  delete mgroot_;
  if (trace_dtor) std::cout << "[DTOR] linearMGDriver delete mgtlist_" << std::endl;
  delete mgtlist_;
  if (trace_dtor) std::cout << "[DTOR] linearMGDriver delete[] temp" << std::endl;
  delete [] temp;
}

void linearMGDriver::SynchronizeCorrectionBoundaries(int stage) {
  linmgtlist_->DoTaskListOneStage(pmy_mesh_, stage);
}


//----------------------------------------------------------------------------------------
//! \brief Report coefficient contrast and coarse-operator consistency by MG level.

void linearMGDriver::PrintCoefficientDiagnostics() {
  auto fingerprint_value = [](Real value, std::uint64_t address) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(Real));
    std::uint64_t h = bits ^ address;
    h ^= h >> 30; h *= UINT64_C(0xbf58476d1ce4e5b9);
    h ^= h >> 27; h *= UINT64_C(0x94d049bb133111eb);
    return h ^ (h >> 31);
  };
  auto report_level = [&](const char *kind, int lev, bool root_grid) {
    Real vmin[9] = {std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max()};
    Real vmax[11] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                     0.0, 0.0, 0.0, 0.0, 0.0};
    Real sums[4] = {0.0, 0.0, 0.0, 0.0};
    std::uint64_t hashes[2] = {0, 0};
    long long invalid_rows[2] = {0, 0};
    int nx = 0, ny = 0, nz = 0;
    if (!root_grid) {
      const int ll = nmblevel_ - 1 - lev;
      nx = pmy_mesh_->block_size.nx1 >> ll;
      ny = pmy_mesh_->block_size.nx2 >> ll;
      nz = pmy_mesh_->block_size.nx3 >> ll;
    }

    auto scan = [&](linearMG *pmg) {
      const int ll = pmg->nlevel_ - 1 - lev;
      nx = pmg->size_.nx1 >> ll;
      ny = pmg->size_.nx2 >> ll;
      nz = pmg->size_.nx3 >> ll;
      const int is = pmg->ngh_, js = pmg->ngh_, ks = pmg->ngh_;
      const int ie = is + nx - 1, je = js + ny - 1, ke = ks + nz - 1;
      const AthenaArray<Real> &c = pmg->coeff_[lev];
      const AthenaArray<Real> &a = pmg->matrix_[lev];
      for (int k = ks; k <= ke; ++k) {
        for (int j = js; j <= je; ++j) {
          for (int i = is; i <= ie; ++i) {
            for (int n = 0; n < ncoeff_; ++n) {
              const Real value = c(n,k,j,i);
              sums[0] += std::abs(value);
              sums[1] += value*value;
              const std::uint64_t address =
                  (static_cast<std::uint64_t>(root_grid ? 0 : pmg->pmy_block_->gid)
                   << 40) ^ (static_cast<std::uint64_t>(lev) << 32)
                  ^ (static_cast<std::uint64_t>(k) << 24)
                  ^ (static_cast<std::uint64_t>(j) << 16)
                  ^ (static_cast<std::uint64_t>(i) << 8)
                  ^ static_cast<std::uint64_t>(n);
              hashes[0] += fingerprint_value(value, address);
            }
            for (int n = 0; n < 7; ++n) {
              const Real value = a(n,k,j,i);
              sums[2] += std::abs(value);
              sums[3] += value*value;
              const std::uint64_t address =
                  (static_cast<std::uint64_t>(root_grid ? 0 : pmg->pmy_block_->gid)
                   << 40) ^ (static_cast<std::uint64_t>(lev) << 32)
                  ^ (static_cast<std::uint64_t>(k) << 24)
                  ^ (static_cast<std::uint64_t>(j) << 16)
                  ^ (static_cast<std::uint64_t>(i) << 8)
                  ^ static_cast<std::uint64_t>(n);
              hashes[1] += fingerprint_value(value, address);
            }
            const Real dccs = c(linearSolver::DCCS,k,j,i);
            const Real diag = a(linearSolver::CCC,k,j,i);
            const Real diffusion_diag = std::abs(diag - dccs);
            const Real reaction_fraction = std::abs(dccs)
                                         / std::max(std::abs(diag), TINY_NUMBER);
            const Real rowsum = diag
                + a(linearSolver::CCM,k,j,i) + a(linearSolver::CCP,k,j,i)
                + a(linearSolver::CMC,k,j,i) + a(linearSolver::CPC,k,j,i)
                + a(linearSolver::MCC,k,j,i) + a(linearSolver::PCC,k,j,i);
            const Real expected_rowsum = dccs
                + c(linearSolver::DXMS,k,j,i) + c(linearSolver::DXPS,k,j,i)
                + c(linearSolver::DYMS,k,j,i) + c(linearSolver::DYPS,k,j,i)
                + c(linearSolver::DZMS,k,j,i) + c(linearSolver::DZPS,k,j,i);
            const Real local_schur_diagonal = expected_rowsum;
            const Real drift_center = dccs - local_schur_diagonal;
            const Real drift_fraction = std::abs(drift_center)
                                      / std::max(std::abs(diag), TINY_NUMBER);
            const Real row_error = std::abs(rowsum - expected_rowsum)
                                 / std::max(std::abs(diag), TINY_NUMBER);
            const Real offdiag_abs =
                std::abs(a(linearSolver::CCM,k,j,i))
              + std::abs(a(linearSolver::CCP,k,j,i))
              + std::abs(a(linearSolver::CMC,k,j,i))
              + std::abs(a(linearSolver::CPC,k,j,i))
              + std::abs(a(linearSolver::MCC,k,j,i))
              + std::abs(a(linearSolver::PCC,k,j,i));
            const Real dominance = (diag - offdiag_abs)
                                 / std::max(std::abs(diag), TINY_NUMBER);
            vmin[0] = std::min(vmin[0], std::abs(dccs));
            vmin[1] = std::min(vmin[1], diffusion_diag);
            vmin[3] = std::min(vmin[3], std::abs(diag));
            vmin[4] = std::min(vmin[4], reaction_fraction);
            vmin[5] = std::min(vmin[5], dccs);
            vmin[6] = std::min(vmin[6], diag);
            vmin[7] = std::min(vmin[7], dominance);
            vmin[8] = std::min(vmin[8], local_schur_diagonal);
            vmax[0] = std::max(vmax[0], std::abs(dccs));
            vmax[1] = std::max(vmax[1], diffusion_diag);
            vmax[3] = std::max(vmax[3], std::abs(diag));
            vmax[4] = std::max(vmax[4], reaction_fraction);
            vmax[5] = std::max(vmax[5], row_error);
            vmax[7] = std::max(vmax[7], dccs);
            vmax[8] = std::max(vmax[8], diag);
            vmax[9] = std::max(vmax[9], local_schur_diagonal);
            vmax[10] = std::max(vmax[10], drift_fraction);
            if (!(diag > 0.0) || !std::isfinite(diag)) ++invalid_rows[0];

            const int face_ids[6] = {linearSolver::CCM, linearSolver::CCP,
                                     linearSolver::CMC, linearSolver::CPC,
                                     linearSolver::MCC, linearSolver::PCC};
            for (int n = 0; n < 6; ++n) {
              const Real face = std::abs(a(face_ids[n],k,j,i));
              if (face > 0.0) vmin[2] = std::min(vmin[2], face);
              vmax[2] = std::max(vmax[2], face);
              if (a(face_ids[n],k,j,i) > 0.0
                  || !std::isfinite(a(face_ids[n],k,j,i))) ++invalid_rows[1];
            }
            auto update_asymmetry = [&](Real lhs, Real rhs) {
              vmax[6] = std::max(vmax[6], std::abs(lhs-rhs)
                  /std::max({std::abs(lhs), std::abs(rhs), TINY_NUMBER}));
            };
            if (i < ie)
              update_asymmetry(a(linearSolver::CCP,k,j,i),
                               a(linearSolver::CCM,k,j,i+1));
            if (j < je)
              update_asymmetry(a(linearSolver::CPC,k,j,i),
                               a(linearSolver::CMC,k,j+1,i));
            if (k < ke)
              update_asymmetry(a(linearSolver::PCC,k,j,i),
                               a(linearSolver::MCC,k+1,j,i));
          }
        }
      }
    };

    if (root_grid) {
      scan(static_cast<linearMG*>(mgroot_));
    } else {
      for (Multigrid *base : vmg_) scan(static_cast<linearMG*>(base));
    }
#ifdef MPI_PARALLEL
    MPI_Allreduce(MPI_IN_PLACE, vmin, 9, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, vmax, 11, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, sums, 4, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, hashes, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, invalid_rows, 2, MPI_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    if (Globals::my_rank == 0) {
      const Real face_contrast = vmax[2]/std::max(vmin[2], TINY_NUMBER);
      std::cout << "[NRFLD coefficients] solve=" << coefficient_diagnostic_count_
                << " kind=" << kind << " level=" << lev
                << " cells=" << nx << "x" << ny << "x" << nz
                << " DCCS=[" << vmin[0] << "," << vmax[0] << "]"
                << " diffusion_diag=[" << vmin[1] << "," << vmax[1] << "]"
                << " face_abs=[" << vmin[2] << "," << vmax[2] << "]"
                << " face_contrast=" << face_contrast
                << " diag=[" << vmin[3] << "," << vmax[3] << "]"
                << " reaction_fraction=[" << vmin[4] << "," << vmax[4] << "]"
                << " signed_DCCS=[" << vmin[5] << "," << vmax[7] << "]"
                << " signed_diag=[" << vmin[6] << "," << vmax[8] << "]"
                << " local_schur=[" << vmin[8] << "," << vmax[9] << "]"
                << " drift_fraction_max=" << vmax[10]
                << " dominance_min=" << vmin[7]
                << " nonpositive_diag=" << invalid_rows[0]
                << " positive_or_nonfinite_offdiag=" << invalid_rows[1]
                << " row_error_max=" << vmax[5]
                << " face_asymmetry_max=" << vmax[6] << std::endl;
      std::cout << "[NRFLD coefficient fingerprint] solve="
                << coefficient_diagnostic_count_
                << " kind=" << kind << " level=" << lev
                << " coeff_l1=" << sums[0]
                << " coeff_l2=" << std::sqrt(sums[1])
                << " matrix_l1=" << sums[2]
                << " matrix_l2=" << std::sqrt(sums[3])
                << " coeff_hash=" << hashes[0]
                << " matrix_hash=" << hashes[1] << std::endl;
    }
  };

  for (int lev = nmblevel_ - 1; lev >= 0; --lev)
    report_level("meshblock", lev, false);
  linearMG *root = static_cast<linearMG*>(mgroot_);
  for (int lev = root->nlevel_ - 1; lev >= 0; --lev)
    report_level("root", lev, true);
  // AMR octets sit between MeshBlock and root levels.  Include their active
  // cells so a cache comparison also detects stale restricted coefficients
  // or matrices at a refinement boundary.
  for (int lev = nreflevel_ - 1; lev >= 0; --lev) {
    std::uint64_t hashes[2] = {0, 0};
    long long octet_count = noctets_[lev];
    Real row_error_max = 0.0;
    for (int o = 0; o < noctets_[lev]; ++o) {
      const MGOctet &oct = octets_[lev][o];
      const std::uint64_t location =
          (static_cast<std::uint64_t>(oct.loc.lx1) << 42)
          ^ (static_cast<std::uint64_t>(oct.loc.lx2) << 21)
          ^ static_cast<std::uint64_t>(oct.loc.lx3);
      for (int k = os_; k <= oe_; ++k) {
        for (int j = os_; j <= oe_; ++j) {
          for (int i = os_; i <= oe_; ++i) {
            const std::uint64_t cell = location
                ^ (static_cast<std::uint64_t>(lev) << 56)
                ^ (static_cast<std::uint64_t>(k) << 12)
                ^ (static_cast<std::uint64_t>(j) << 8)
                ^ (static_cast<std::uint64_t>(i) << 4);
            for (int n = 0; n < ncoeff_; ++n)
              hashes[0] += fingerprint_value(oct.coeff(n,k,j,i),
                                              cell ^ static_cast<std::uint64_t>(n));
            for (int n = 0; n < 7; ++n)
              hashes[1] += fingerprint_value(oct.matrix(n,k,j,i),
                                              cell ^ static_cast<std::uint64_t>(n));
            const Real diag = oct.matrix(linearSolver::CCC,k,j,i);
            const Real actual = diag
                + oct.matrix(linearSolver::CCM,k,j,i)
                + oct.matrix(linearSolver::CCP,k,j,i)
                + oct.matrix(linearSolver::CMC,k,j,i)
                + oct.matrix(linearSolver::CPC,k,j,i)
                + oct.matrix(linearSolver::MCC,k,j,i)
                + oct.matrix(linearSolver::PCC,k,j,i);
            const Real expected = oct.coeff(linearSolver::DCCS,k,j,i)
                + oct.coeff(linearSolver::DXMS,k,j,i)
                + oct.coeff(linearSolver::DXPS,k,j,i)
                + oct.coeff(linearSolver::DYMS,k,j,i)
                + oct.coeff(linearSolver::DYPS,k,j,i)
                + oct.coeff(linearSolver::DZMS,k,j,i)
                + oct.coeff(linearSolver::DZPS,k,j,i);
            row_error_max = std::max(row_error_max,
                std::abs(actual - expected)
                / std::max(std::abs(diag), TINY_NUMBER));
          }
        }
      }
    }
#ifdef MPI_PARALLEL
    MPI_Allreduce(MPI_IN_PLACE, hashes, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &octet_count, 1, MPI_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &row_error_max, 1, MPI_ATHENA_REAL, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    if (Globals::my_rank == 0) {
      std::cout << "[NRFLD octet fingerprint] solve="
                << coefficient_diagnostic_count_ << " level=" << lev
                << " octets=" << octet_count
                << " coeff_hash=" << hashes[0]
                << " matrix_hash=" << hashes[1]
                << " row_error_max=" << row_error_max << std::endl;
    }
  }
}


//----------------------------------------------------------------------------------------
//! \fn linearMG::linearMG(linearMGDriver *pmd, MeshBlock *pmb, ParameterInput *pin, NewtonRaphson *pnr)
//! \brief linearMG constructor

linearMG::linearMG(linearMGDriver *pmd, MeshBlock *pmb, ParameterInput *pin, NewtonRaphson *pnr)
  : Multigrid(pmd, pmb, 1, pmb != nullptr && !pmd->NeedsMultigridStorage()),
  // pmd_(pmd),
  omega_(pmd->omega_), fsmoother_(pmd->fsmoother_),
  pnr_(pnr) {
  btype = btypef = BoundaryQuantity::mg;
  pmgbval = pmd->NeedsMultigridStorage()
      ? new MGBoundaryValues(this, mg_block_bcs_) : nullptr;
}


//----------------------------------------------------------------------------------------
//! \fn linearMG::~linearMG()
//! \brief linearMG deconstructor

linearMG::~linearMG() {
  const bool trace_dtor = (std::getenv("ATHENA_TRACE_DTOR") != nullptr);
  if (trace_dtor) {
    std::cout << "[DTOR] linearMG block="
              << (pmy_block_ ? pmy_block_->gid : -1)
              << " delete pmgbval ptr=" << pmgbval << std::endl;
  }
  delete pmgbval;
}


//----------------------------------------------------------------------------------------
//! \fn void linearMGDriver::Solve(int stage, Real dt)
//! \brief load the data and solve

//----------------------------------------------------------------------------------------
//! \brief Reference PCG solve for a single uniform MeshBlock.
//!
//! This bypasses the coarse hierarchy to distinguish a fine-grid Schur/Jacobian error
//! from a multigrid-preconditioner failure in strongly diffusive uniform-grid problems.
void linearMGDriver::SolveUniformPCG(int stage) {
  if (nranks_ != 1 || pmy_mesh_->nbtotal != 1 || pmy_mesh_->nblocal != 1
      || pmy_mesh_->multilevel || vmg_.size() != 1) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::SolveUniformPCG" << std::endl
        << "nrfld/uniform_pcg requires one MPI rank, one MeshBlock, and no AMR/SMR."
        << std::endl;
    ATHENA_ERROR(msg);
  }

  linearMG *pmg = static_cast<linearMG*>(vmg_.front());
  NewtonRaphson *pnr = pmg->pnr_;
  MeshBlock *pmb = pnr->pmy_block_;
  if (pmb->prfld->MixedFrameCoupled()) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::SolveUniformPCG" << std::endl
        << "nrfld/uniform_pcg requires mixed-frame coupling to be off." << std::endl;
    ATHENA_ERROR(msg);
  }

  AthenaArray<Real> &delta = pnr->delta_u_;
  const AthenaArray<Real> &src = pnr->src_;
  const AthenaArray<Real> &coeff = pnr->coeff_;
  AthenaArray<Real> x(delta), r(delta), z(delta), p(delta), ap(delta);
  x.ZeroClear();
  r.ZeroClear();
  z.ZeroClear();
  p.ZeroClear();
  ap.ZeroClear();

  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;
  const Real fac = dt_/SQR(pmb->pcoord->dx1f(is));
  long double source2 = 0.0L;
  long double rz = 0.0L;
  for (int k = ks; k <= ke; ++k)
    for (int j = js; j <= je; ++j)
      for (int i = is; i <= ie; ++i) {
        const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
        if (!(diag > 0.0) || !std::isfinite(diag)) {
          std::stringstream msg;
          msg << "### FATAL ERROR in linearMGDriver::SolveUniformPCG" << std::endl
              << "Nonpositive or nonfinite diagonal at (k,j,i)=("
              << k << "," << j << "," << i << ")." << std::endl;
          ATHENA_ERROR(msg);
        }
        r(k,j,i) = src(k,j,i);
        z(k,j,i) = r(k,j,i)/diag;
        p(k,j,i) = z(k,j,i);
        source2 += static_cast<long double>(src(k,j,i))*src(k,j,i);
        rz += static_cast<long double>(r(k,j,i))*z(k,j,i);
      }
  const long double source_norm = std::sqrt(
      std::max(source2, std::numeric_limits<long double>::min()));
  Real relative_residual = static_cast<Real>(std::sqrt(source2)/source_norm);
  int iterations = 0;
  bool breakdown = false;
  while (relative_residual > uniform_pcg_threshold_
         && iterations < uniform_pcg_max_iterations_) {
    delta = p;
    linmgtlist_->DoTaskListOneStage(pmy_mesh_, stage);
    long double pap = 0.0L;
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i) {
          const Real value = SchurStencil::Apply(coeff,delta,fac,k,j,i);
          ap(k,j,i) = value;
          pap += static_cast<long double>(p(k,j,i))*value;
        }
    if (!(pap > 0.0L) || !std::isfinite(static_cast<Real>(pap))
        || !std::isfinite(static_cast<Real>(rz))) {
      breakdown = true;
      break;
    }
    const Real alpha = static_cast<Real>(rz/pap);
    long double residual2 = 0.0L;
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i) {
          x(k,j,i) += alpha*p(k,j,i);
          r(k,j,i) -= alpha*ap(k,j,i);
          residual2 += static_cast<long double>(r(k,j,i))*r(k,j,i);
        }
    relative_residual = static_cast<Real>(std::sqrt(residual2)/source_norm);
    ++iterations;
    if (relative_residual <= uniform_pcg_threshold_) break;

    long double rz_new = 0.0L;
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i) {
          const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
          z(k,j,i) = r(k,j,i)/diag;
          rz_new += static_cast<long double>(r(k,j,i))*z(k,j,i);
        }
    if (!(rz_new >= 0.0L) || !std::isfinite(static_cast<Real>(rz_new))) {
      breakdown = true;
      break;
    }
    const Real beta = static_cast<Real>(rz_new/rz);
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i)
          p(k,j,i) = z(k,j,i) + beta*p(k,j,i);
    rz = rz_new;
  }

  delta = x;
  linmgtlist_->DoTaskListOneStage(pmy_mesh_, stage);
  if (Globals::my_rank == 0) {
    std::cout << "[LINEAR_PCG] iterations=" << iterations
              << " relative_residual=" << relative_residual
              << " target=" << uniform_pcg_threshold_
              << " breakdown=" << breakdown << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! \brief Build the exact R A_h P hierarchy for a uniform MeshBlock topology.
//!
//! Restriction is the existing eight-cell volume average and prolongation is piecewise
//! constant, its scaled transpose, in the production path.  A seven-point fine operator
//! therefore remains exactly seven-point on every coarse level.  The former wider RAP
//! builder is retained for explicit galerkin_27_experimental use with trilinear transfer.
void linearMGDriver::BuildGalerkinHierarchy() {
  if (!galerkin_coarse_operator_) return;

  auto floor_half = [](int q) { return q >= 0 ? q/2 : -((-q + 1)/2); };
  auto build_level = [&](linearMG *owner, const AthenaArray<Real> &fine,
                         AthenaArray<Real> &coarse,
                         int fnx, int fny, int fnz, int ngh) {
    const int cnx = fnx/2, cny = fny/2, cnz = fnz/2;
    for (int ck = 0; ck < cnz; ++ck) {
      const int k = ngh + ck;
      for (int cj = 0; cj < cny; ++cj) {
        const int j = ngh + cj;
        for (int ci = 0; ci < cnx; ++ci) {
          const int i = ngh + ci;
          for (int n = 0; n < nmatrix_; ++n)
            coarse(n,k,j,i) = 0.0;

          for (int ok = 0; ok < 2; ++ok) {
            const int fk = ngh + 2*ck + ok;
            for (int oj = 0; oj < 2; ++oj) {
              const int fj = ngh + 2*cj + oj;
              for (int oi = 0; oi < 2; ++oi) {
                const int fi = ngh + 2*ci + oi;
                for (int s = 0; s < nmatrix_; ++s) {
                  const Real a = fine(s,fk,fj,fi);
                  if (a == 0.0) continue;
                  const int gk = 2*ck + ok + linearSolver::matrix_offset_k[s];
                  const int gj = 2*cj + oj + linearSolver::matrix_offset_j[s];
                  const int gi = 2*ci + oi + linearSolver::matrix_offset_i[s];
                  auto physical = [&](BoundaryFace face) {
                    const BoundaryFlag flag = owner->mg_block_bcs_[face];
                    return flag != BoundaryFlag::block && flag != BoundaryFlag::periodic;
                  };
                  // RSG correction boundaries prescribe zero ghost-centre values.  Such
                  // fine-grid columns are not coarse unknowns and must be eliminated from
                  // R A_h P instead of trilinearly extrapolated beyond the domain.
                  if ((gi < 0 && physical(inner_x1))
                      || (gi >= fnx && physical(outer_x1))
                      || (gj < 0 && physical(inner_x2))
                      || (gj >= fny && physical(outer_x2))
                      || (gk < 0 && physical(inner_x3))
                      || (gk >= fnz && physical(outer_x3))) continue;
                  const int pk = floor_half(gk), pj = floor_half(gj), pi = floor_half(gi);
                  const int nk = pk + ((gk - 2*pk) == 0 ? -1 : 1);
                  const int nj = pj + ((gj - 2*pj) == 0 ? -1 : 1);
                  const int ni = pi + ((gi - 2*pi) == 0 ? -1 : 1);
                  const int dk[2] = {pk, nk};
                  const int dj[2] = {pj, nj};
                  const int di[2] = {pi, ni};
                  const bool constant = fprolongation_ == 2;
                  const Real weight[2] = {constant ? 1.0 : 0.75, 0.25};
                  const int nweight = constant ? 1 : 2;
                  for (int wk = 0; wk < nweight; ++wk)
                    for (int wj = 0; wj < nweight; ++wj)
                      for (int wi = 0; wi < nweight; ++wi) {
                        const int sok = dk[wk] - ck;
                        const int soj = dj[wj] - cj;
                        const int soi = di[wi] - ci;
                        const int index = linearSolver::MatrixIndexFromOffset(
                            sok, soj, soi);
                        if (index < 0) {
                          std::stringstream msg;
                          msg << "### FATAL ERROR in BuildGalerkinHierarchy" << std::endl
                              << "RAP generated support outside the 27-point stencil."
                              << std::endl;
                          ATHENA_ERROR(msg);
                        }
                        if (!experimental_27_point_galerkin_
                            && index >= linearSolver::NMATRIX) {
                          std::stringstream msg;
                          msg << "### FATAL ERROR in BuildGalerkinHierarchy" << std::endl
                              << "The production constant-transfer RAP generated an "
                              << "edge/corner coupling.  Its exact support must remain "
                              << "seven-point; use galerkin_27_experimental only for an "
                              << "intentional wider-transfer experiment." << std::endl;
                          ATHENA_ERROR(msg);
                        }
                        coarse(index,k,j,i) += 0.125*a
                            *weight[wk]*weight[wj]*weight[wi];
                      }
                }
              }
            }
          }
        }
      }
    }
  };

  auto build_object = [&](linearMG *pmg) {
    for (int lev = pmg->nlevel_ - 1; lev > 0; --lev) {
      const int shift = pmg->nlevel_ - 1 - lev;
      build_level(pmg, pmg->matrix_[lev], pmg->matrix_[lev-1],
                  pmg->size_.nx1 >> shift, pmg->size_.nx2 >> shift,
                  pmg->size_.nx3 >> shift, pmg->ngh_);
    }
  };

#pragma omp parallel for num_threads(nthreads_)
  for (auto itr = vmg_.begin(); itr < vmg_.end(); ++itr)
    build_object(static_cast<linearMG*>(*itr));

  // Each uniform MeshBlock contributes its one-cell coarsest Galerkin row to
  // the finest root-grid level.  Summation is safe because exactly one rank
  // owns each gid and all other entries are initialized to zero.
  std::vector<Real> rows(static_cast<std::size_t>(nbtotal_)
                         *nmatrix_, 0.0);
  for (auto *base : vmg_) {
    linearMG *pmg = static_cast<linearMG*>(base);
    const int ngh = pmg->ngh_;
    const int gid = pmg->pmy_block_->gid;
    for (int n = 0; n < nmatrix_; ++n)
      rows[static_cast<std::size_t>(gid)*nmatrix_ + n]
          = pmg->matrix_[0](n,ngh,ngh,ngh);
  }
#ifdef MPI_PARALLEL
  MPI_Allreduce(MPI_IN_PLACE, rows.data(),
                static_cast<int>(rows.size()), MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  linearMG *root = static_cast<linearMG*>(mgroot_);
  const int root_finest = root->nlevel_ - 1;
  const int rngh = root->ngh_;
  for (int gid = 0; gid < nbtotal_; ++gid) {
    const LogicalLocation &loc = pmy_mesh_->loclist[gid];
    const int i = rngh + static_cast<int>(loc.lx1);
    const int j = rngh + static_cast<int>(loc.lx2);
    const int k = rngh + static_cast<int>(loc.lx3);
    for (int n = 0; n < nmatrix_; ++n)
      root->matrix_[root_finest](n,k,j,i) =
          rows[static_cast<std::size_t>(gid)*nmatrix_ + n];
  }
  build_object(root);
  if (Globals::my_rank == 0 && fshowdef_) {
    std::cout << "[LINEAR_MG_GALERKIN] rebuilt " << nmatrix_
              << "-point RAP hierarchy"
              << (experimental_27_point_galerkin_ ? " (experimental)" : "")
              << std::endl;
  }
}

void linearMGDriver::ApplyJacobiPreconditioner(const FGMRESBlockVector &rhs,
                                                FGMRESBlockVector &out, int &calls) {
  for (std::size_t b = 0; b < rhs.size(); ++b) {
    linearMG *pmg = static_cast<linearMG*>(vmg_[b]);
    MeshBlock *pmb = pmg->pmy_block_;
    const AthenaArray<Real> &coeff = pmg->pnr_->coeff_;
    const Real fac = dt_/SQR(pmb->pcoord->dx1f(pmb->is));
    out[b].ZeroClear();
    for (int k = pmb->ks; k <= pmb->ke; ++k)
      for (int j = pmb->js; j <= pmb->je; ++j)
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
          if (!std::isfinite(diag) || diag == 0.0)
            throw std::runtime_error("nonfinite or zero NR-FLD Schur Jacobi diagonal");
          if (fgmres_compact_basis_)
            out[b](k-pmb->ks,j-pmb->js,i-pmb->is) =
                rhs[b](k-pmb->ks,j-pmb->js,i-pmb->is)/diag;
          else
            out[b](k,j,i) = rhs[b](k,j,i)/diag;
        }
  }
  ++calls;
}

void linearMGDriver::ApplyMGPreconditioner(const FGMRESBlockVector &rhs,
                                           FGMRESBlockVector &z,
                                           int &preconditioner_calls) {
  current_level_ = fmglevel_ = ntotallevel_ - 1;
  // The initial residual/operator setup can leave the root MG object at its
  // coarsest level.  A V-cycle starts from the finest root level; otherwise
  // RestrictBlock() decrements it below zero and the coarse boundary update
  // dereferences an unallocated AthenaArray.
  mgroot_->current_level_ = nrootlevel_ - 1;
  for (std::size_t b = 0; b < rhs.size(); ++b) {
    linearMG *pmg = static_cast<linearMG*>(vmg_[b]);
    pmg->current_level_ = pmg->nlevel_ - 1;
    pmg->u_[pmg->current_level_].ZeroClear();
    pmg->src_[pmg->current_level_].ZeroClear();
    MeshBlock *pmb = pmg->pmy_block_;
    const int ngh = pmg->ngh_;
    for (int k = pmb->ks; k <= pmb->ke; ++k) {
      const int mk = k - pmb->ks + ngh;
      for (int j = pmb->js; j <= pmb->je; ++j) {
        const int mj = j - pmb->js + ngh;
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          const int mi = i - pmb->is + ngh;
          pmg->src_[pmg->current_level_](0,mk,mj,mi) = (fgmres_compact_basis_
              ? rhs[b](k-pmb->ks,j-pmb->js,i-pmb->is) : rhs[b](k,j,i));
        }
      }
    }
  }
  // FGMRES invokes the V-cycle directly rather than through
  // SolveIterativeFixedTimes().  Diagnose only the first preconditioner
  // application in each linear solve to bound the log and diagnostic cost.
  const Real scale_tol = 16.0*std::numeric_limits<Real>::epsilon()
                       * std::max(std::abs(stage_diagnostic_reference_scale_),
                                  static_cast<Real>(1.0));
  const bool diagnose_first_call = stage_diagnostics_ && preconditioner_calls == 0
      && std::abs(coarse_corr_scale_ - stage_diagnostic_reference_scale_) <= scale_tol;
  for (int cycle = 0; cycle < fgmres_mg_vcycles_; ++cycle) {
    stage_diagnostic_vcycle_ = cycle;
    stage_diagnostics_active_ = diagnose_first_call && cycle <= 1;
    SolveVCycle(npresmooth_, npostsmooth_);
    stage_diagnostics_active_ = false;
  }
  ++preconditioner_calls;
  for (std::size_t b = 0; b < z.size(); ++b) {
    linearMG *pmg = static_cast<linearMG*>(vmg_[b]);
    MeshBlock *pmb = pmg->pmy_block_;
    const int ngh = pmg->ngh_;
    z[b].ZeroClear();
    for (int k = pmb->ks; k <= pmb->ke; ++k) {
      const int mk = k - pmb->ks + ngh;
      for (int j = pmb->js; j <= pmb->je; ++j) {
        const int mj = j - pmb->js + ngh;
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          const int mi = i - pmb->is + ngh;
          (fgmres_compact_basis_
              ? z[b](k-pmb->ks,j-pmb->js,i-pmb->is) : z[b](k,j,i)) = pmg->u_[pmg->current_level_](0,mk,mj,mi);
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \brief Restarted right-preconditioned FGMRES on the distributed fine-grid operator.
//!
//! Fine-grid matvecs use the same MeshBlock correction boundary exchange as NRFLD.
//! The selected SchurPreconditioner supplies a right-preconditioned direction;
//! FGMRES also permits a nonstationary MG V-cycle response.
void linearMGDriver::LoadSchurCorrection(const FGMRESBlockVector &x,
                                         const SchurVectorOps &vector_ops,
                                         int stage) {
    for (std::size_t b = 0; b < x.size(); ++b) {
      linearMG *pmg = static_cast<linearMG*>(vmg_[b]);
      MeshBlock *pmb = pmg->pmy_block_;
      AthenaArray<Real> &delta = pmg->pnr_->delta_u_;
      delta.ZeroClear();
      for (int k = pmb->ks; k <= pmb->ke; ++k)
        for (int j = pmb->js; j <= pmb->je; ++j)
          for (int i = pmb->is; i <= pmb->ie; ++i)
            delta(k,j,i) = vector_ops.At(x,b,k,j,i);
    }
    linmgtlist_->DoTaskListOneStage(pmy_mesh_, stage);
}

void linearMGDriver::ApplySchurOperator(const FGMRESBlockVector &x,
                                       FGMRESBlockVector &y,
                                       const SchurVectorOps &vector_ops,
                                       int stage) {
    LoadSchurCorrection(x,vector_ops,stage);
    if (NRFLDPrototype::CenteredFaceTrial())
      static_cast<NRFLDDriver*>(static_cast<linearMG*>(vmg_.front())
          ->pnr_->pmy_driver_)->SyncCorrectionFaceMoments();
    if (NRFLDPrototype::Enabled() && NRFLDPrototype::DifferenceJv()) {
      // A secant of the frozen-coefficient radiation residual.  The Newton
      // state and Krylov direction already have identical coarse/fine ghost
      // operators, so this includes the shared interface flux in Jv.  Keep
      // the subtraction in long double to resolve small Krylov directions.
      constexpr long double h = 1.0e-4L;
      for (std::size_t b = 0; b < y.size(); ++b) {
        linearMG *pmg = static_cast<linearMG*>(vmg_[b]);
        MeshBlock *pmb = pmg->pmy_block_;
        const AthenaArray<Real> &u = pmg->pnr_->u_;
        const AthenaArray<Real> &uold = pmg->pnr_->uold_;
        const AthenaArray<Real> &delta = pmg->pnr_->delta_u_;
        const AthenaArray<Real> &coeff = pmg->pnr_->coeff_;
        const long double fac = static_cast<long double>(dt_)
            /SQR(static_cast<long double>(pmb->pcoord->dx1f(pmb->is)));
        y[b].ZeroClear();
        for (int k = pmb->ks; k <= pmb->ke; ++k)
          for (int j = pmb->js; j <= pmb->je; ++j)
            for (int i = pmb->is; i <= pmb->ie; ++i) {
              const long double center = u(k,j,i);
              const long double direction = delta(k,j,i);
              const long double old = uold(k,j,i);
              const long double neighbor[6] = {
                  u(k,j,i-1),u(k,j,i+1),u(k,ActiveJ(u,j-1),i),u(k,ActiveJ(u,j+1),i),
                  u(ActiveK(u,k-1),j,i),u(ActiveK(u,k+1),j,i)};
              const long double neighbor_direction[6] = {
                  delta(k,j,i-1),delta(k,j,i+1),delta(k,ActiveJ(delta,j-1),i),
                  delta(k,ActiveJ(delta,j+1),i),delta(ActiveK(delta,k-1),j,i),delta(ActiveK(delta,k+1),j,i)};
              long double base = center-old;
              long double trial = center+h*direction-old;
              for (int face = 0; face < 6; ++face) {
                const long double d = -coeff(linearSolver::DXMF+face,k,j,i);
                base -= fac*d*(neighbor[face]-center);
                trial -= fac*d*((neighbor[face]+h*neighbor_direction[face])
                                -(center+h*direction));
              }
              vector_ops.At(y,b,k,j,i) = static_cast<Real>((trial-base)/h);
            }
      }
      return;
    }
    for (std::size_t b = 0; b < y.size(); ++b) {
      linearMG *pmg = static_cast<linearMG*>(vmg_[b]);
      MeshBlock *pmb = pmg->pmy_block_;
      const AthenaArray<Real> &delta = pmg->pnr_->delta_u_;
      const AthenaArray<Real> &coeff = pmg->pnr_->coeff_;
      const Real fac = dt_/SQR(pmb->pcoord->dx1f(pmb->is));
      y[b].ZeroClear();
      for (int k = pmb->ks; k <= pmb->ke; ++k) {
        for (int j = pmb->js; j <= pmb->je; ++j) {
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            if (NRFLDPrototype::CenteredFaceTrial()) {
              const long double center = delta(k,j,i);
              long double face_sum = coeff(linearSolver::DCCF,k,j,i);
              long double centered_value = static_cast<long double>(
                  coeff(linearSolver::DCCS,k,j,i))*center;
              const long double neighbor[6] = {
                  delta(k,j,i-1),delta(k,j,i+1),delta(k,ActiveJ(delta,j-1),i),
                  delta(k,ActiveJ(delta,j+1),i),delta(ActiveK(delta,k-1),j,i),delta(ActiveK(delta,k+1),j,i)};
              for (int face = 0; face < 6; ++face) {
                const long double flux = coeff(linearSolver::DXMF+face,k,j,i);
                face_sum += flux;
                centered_value -= static_cast<long double>(fac)
                    *static_cast<NRFLD*>(pmg->pnr_)->CenteredInterfaceFaceTerm(
                        delta,-flux,neighbor[face],center,face,k,j,i);
                centered_value += static_cast<long double>(
                    coeff(linearSolver::DXMS+face,k,j,i))*neighbor[face];
              }
              centered_value += static_cast<long double>(fac)*face_sum*center;
              vector_ops.At(y,b,k,j,i) = static_cast<Real>(centered_value);
              continue;
            }
            Real value = SchurStencil::Apply(coeff,delta,fac,k,j,i);
            if (fgmres_flux_form_matvec_) {
              // Reorder the same seven-point row into center plus neighbor
              // differences. The large diffusion diagonal then cancels its
              // off-diagonals before multiplication by a nearly uniform x.
              constexpr int faces[6] = {
                  linearSolver::DXMF, linearSolver::DXPF,
                  linearSolver::DYMF, linearSolver::DYPF,
                  linearSolver::DZMF, linearSolver::DZPF};
              constexpr int sources[6] = {
                  linearSolver::DXMS, linearSolver::DXPS,
                  linearSolver::DYMS, linearSolver::DYPS,
                  linearSolver::DZMS, linearSolver::DZPS};
              const Real neighbors[6] = {
                  delta(k,j,i-1), delta(k,j,i+1), delta(k,ActiveJ(delta,j-1),i),
                  delta(k,ActiveJ(delta,j+1),i), delta(ActiveK(delta,k-1),j,i), delta(ActiveK(delta,k+1),j,i)};
              const long double center = delta(k,j,i);
              long double local = coeff(linearSolver::DCCS,k,j,i)
                  + static_cast<long double>(fac)*coeff(linearSolver::DCCF,k,j,i);
              long double flux_value = 0.0L;
              for (int face=0; face<6; ++face) {
                const long double off = static_cast<long double>(fac)
                    *coeff(faces[face],k,j,i) + coeff(sources[face],k,j,i);
                local += off;
                flux_value += off*(static_cast<long double>(neighbors[face])-center);
              }
              value = static_cast<Real>(local*center + flux_value);
            }
            vector_ops.At(y,b,k,j,i) = value;
          }
        }
      }
    }
}

void linearMGDriver::SolveBiCGSTAB(int stage) {
  SchurLinearSystem system(*this,stage,true);
  SchurVectorOps &ops = system.Vectors();
  auto b = ops.Make(), x = ops.Make(), r = ops.Make(), shadow = ops.Make();
  auto p = ops.Make(), v = ops.Make(), s = ops.Make(), t = ops.Make();
  auto phat = ops.Make(), shat = ops.Make(), ax = ops.Make();
  system.ReadRhs(b);
  ops.Copy(r,b);
  ops.Copy(shadow,r);
  const long double bnorm = ops.Norm(b);
  long double rho_old = 1.0L, alpha = 1.0L, omega = 1.0L;
  Real true_relative_residual = bnorm == 0.0L ? 0.0 : 1.0;
  int iterations = 0, preconditioner_calls = 0;
  std::string failure;
  const long double tiny = std::numeric_limits<long double>::min();
  while (true_relative_residual > fgmres_threshold_
         && iterations < fgmres_max_iterations_) {
    const long double rho = ops.Dot(shadow,r);
    if (!std::isfinite(rho) || std::abs(rho) <= tiny) {
      failure = "rho_breakdown";
      break;
    }
    if (iterations == 0) {
      ops.Copy(p,r);
    } else {
      if (!std::isfinite(omega) || std::abs(omega) <= tiny) {
        failure = "omega_breakdown";
        break;
      }
      const Real beta = static_cast<Real>((rho/rho_old)*(alpha/omega));
      ops.Axpy(p,-static_cast<Real>(omega),v);
      ops.Scale(p,beta);
      ops.Axpy(p,1.0,r);
    }
    system.ApplyPreconditioner(*solver_->Preconditioner(),p,phat,preconditioner_calls);
    system.Apply(phat,v);
    const long double denominator = ops.Dot(shadow,v);
    if (!std::isfinite(denominator) || std::abs(denominator) <= tiny) {
      failure = "alpha_breakdown";
      break;
    }
    alpha = rho/denominator;
    ops.Copy(s,r);
    ops.Axpy(s,-static_cast<Real>(alpha),v);
    const long double snorm = ops.Norm(s);
    if (snorm/bnorm <= fgmres_threshold_) {
      ops.Axpy(x,static_cast<Real>(alpha),phat);
    } else {
      system.ApplyPreconditioner(*solver_->Preconditioner(),s,shat,preconditioner_calls);
      system.Apply(shat,t);
      const long double tnorm2 = ops.Dot(t,t);
      if (!std::isfinite(tnorm2) || tnorm2 <= tiny) {
        failure = "t_breakdown";
        break;
      }
      omega = ops.Dot(t,s)/tnorm2;
      if (!std::isfinite(omega) || std::abs(omega) <= tiny) {
        failure = "omega_breakdown";
        break;
      }
      ops.Axpy(x,static_cast<Real>(alpha),phat);
      ops.Axpy(x,static_cast<Real>(omega),shat);
      ops.Copy(r,s);
      ops.Axpy(r,-static_cast<Real>(omega),t);
    }
    ++iterations;
    const long double recursive_relative = ops.Norm(r)/bnorm;
    if (snorm/bnorm <= fgmres_threshold_
        || recursive_relative <= fgmres_threshold_) {
      system.Apply(x,ax);
      ops.Copy(s,b);
      ops.Axpy(s,-1.0,ax);
      true_relative_residual = static_cast<Real>(ops.Norm(s)/bnorm);
      if (true_relative_residual > fgmres_threshold_) {
        failure = "recursive_true_residual_gap";
        break;
      }
      break;
    }
    rho_old = rho;
  }
  if (bnorm != 0.0L && iterations >= fgmres_max_iterations_
      && true_relative_residual > fgmres_threshold_ && failure.empty())
    failure = "max_iterations";
  if (failure.empty() && bnorm != 0.0L && iterations == 0)
    failure = "no_progress";
  if (!failure.empty()) {
    system.Apply(x,ax);
    ops.Copy(s,b);
    ops.Axpy(s,-1.0,ax);
    true_relative_residual = static_cast<Real>(ops.Norm(s)/bnorm);
  }
  system.StoreCorrection(x);
  if (Globals::my_rank == 0)
    std::cout << "[LINEAR_BICGSTAB] iterations=" << iterations
              << " true_relative_residual=" << true_relative_residual
              << " target=" << fgmres_threshold_
              << " preconditioner=" << solver_->Preconditioner()->Name()
              << " preconditioner_calls=" << preconditioner_calls
              << " reduction_calls=" << ops.ReductionCalls()
              << " failure=" << (failure.empty() ? "none" : failure)
              << std::endl;
  if (!failure.empty() || !std::isfinite(true_relative_residual)
      || true_relative_residual > fgmres_threshold_) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::SolveBiCGSTAB\n"
        << "BiCGSTAB failed: " << failure << ", true relative residual="
        << true_relative_residual << ", iterations=" << iterations << ".\n";
    ATHENA_ERROR(msg);
  }
}

void linearMGDriver::SolveFGMRES(int stage) {
  using BlockVector = FGMRESBlockVector;
  SchurLinearSystem system(*this,stage,fgmres_compact_basis_);
  SchurVectorOps &vector_ops = system.Vectors();
  auto make_vector = [&]() { return vector_ops.Make(); };
  auto at = [&](BlockVector &x, std::size_t b, int k, int j, int i) -> Real& {
    return vector_ops.At(x,b,k,j,i);
  };
  auto cat = [&](const BlockVector &x, std::size_t b,
                 int k, int j, int i) -> Real {
    return vector_ops.At(x,b,k,j,i);
  };
  auto copy = [&](BlockVector &dst, const BlockVector &src) { vector_ops.Copy(dst,src); };
  auto scale = [&](BlockVector &x, Real a) { vector_ops.Scale(x,a); };
  auto axpy = [&](BlockVector &y, Real a, const BlockVector &x) {
    vector_ops.Axpy(y,a,x);
  };
  auto local_dot = [&](const BlockVector &x, const BlockVector &y) {
    return vector_ops.LocalDot(x,y);
  };
  auto reduce_many = [&](std::vector<long double> &values) {
    vector_ops.ReduceMany(values);
  };
  auto dot = [&](const BlockVector &x, const BlockVector &y) {
    return vector_ops.Dot(x,y);
  };
  auto norm = [&](const BlockVector &x) { return vector_ops.Norm(x); };
  auto apply_operator = [&](const BlockVector &x, BlockVector &y) {
    system.Apply(x,y);
  };
  if (fgmres_linearity_check_
      && (fgmres_linearity_check_each_solve_ || fgmres_linearity_check_count_ == 0)) {
    BlockVector lx = make_vector(), ly = make_vector(), lxy = make_vector();
    BlockVector alx = make_vector(), aly = make_vector(), alxy = make_vector();
    BlockVector scaled_x = make_vector(), a_scaled_x = make_vector();
    constexpr Real alpha = -0.375;
    for (std::size_t bidx = 0; bidx < lx.size(); ++bidx) {
      linearMG *pmg = static_cast<linearMG*>(vmg_[bidx]);
      MeshBlock *pmb = pmg->pmy_block_;
      for (int k = pmb->ks; k <= pmb->ke; ++k) {
        for (int j = pmb->js; j <= pmb->je; ++j) {
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            const Real key = 0.173*(pmg->pmy_block_->gid + 1)
                           + 0.119*(i - pmb->is + 1)
                           + 0.071*(j - pmb->js + 1)
                           + 0.043*(k - pmb->ks + 1);
            at(lx,bidx,k,j,i) = std::sin(key) + 0.1*std::cos(2.3*key);
            at(ly,bidx,k,j,i) = std::cos(1.7*key) - 0.2*std::sin(0.7*key);
            at(lxy,bidx,k,j,i) = at(lx,bidx,k,j,i) + at(ly,bidx,k,j,i);
            at(scaled_x,bidx,k,j,i) = alpha*at(lx,bidx,k,j,i);
          }
        }
      }
    }
    apply_operator(lx, alx);
    apply_operator(ly, aly);
    apply_operator(lxy, alxy);
    apply_operator(scaled_x, a_scaled_x);
    const long double add_scale = std::max(
        norm(alxy), std::max(norm(alx) + norm(aly), 1.0e-300L));
    const long double hom_scale = std::max(
        norm(a_scaled_x), std::max(std::abs(alpha)*norm(alx), 1.0e-300L));
    for (std::size_t bidx = 0; bidx < alxy.size(); ++bidx) {
      MeshBlock *pmb = static_cast<linearMG*>(vmg_[bidx])->pmy_block_;
      for (int k = pmb->ks; k <= pmb->ke; ++k)
        for (int j = pmb->js; j <= pmb->je; ++j)
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            at(alxy,bidx,k,j,i) -= at(alx,bidx,k,j,i) + at(aly,bidx,k,j,i);
            at(a_scaled_x,bidx,k,j,i) -= alpha*at(alx,bidx,k,j,i);
          }
    }
    const Real additivity = static_cast<Real>(norm(alxy)/add_scale);
    const Real homogeneity = static_cast<Real>(norm(a_scaled_x)/hom_scale);
    if (Globals::my_rank == 0) {
      std::cout << "[LINEAR_FGMRES_LINEARITY] additivity_rel=" << additivity
                << " homogeneity_rel=" << homogeneity
                << " alpha=" << alpha
                << " cycle=" << pmy_mesh_->ncycle
                << " multilevel=" << pmy_mesh_->multilevel << std::endl;
    }
    ++fgmres_linearity_check_count_;
  }
  int preconditioner_calls = 0;
  auto apply_preconditioner = [&](const BlockVector &rhs, BlockVector &z) {
    system.ApplyPreconditioner(*solver_->Preconditioner(),rhs,z,preconditioner_calls);
  };

  std::vector<int> current_gids;
  current_gids.reserve(vmg_.size());
  for (auto *base : vmg_)
    current_gids.push_back(static_cast<linearMG*>(base)->pmy_block_->gid);
  const bool cache_matches = fgmres_cache_compact_ == fgmres_compact_basis_
      && current_gids == fgmres_cache_gids_
      && fgmres_v_cache_.size() == static_cast<std::size_t>(fgmres_restart_ + 1)
      && fgmres_z_cache_.size() == static_cast<std::size_t>(fgmres_restart_);
  bool workspace_rebuilt = false;
  if (fgmres_reuse_basis_ && !cache_matches) {
    fgmres_v_cache_.clear();
    fgmres_z_cache_.clear();
    fgmres_v_cache_.reserve(fgmres_restart_ + 1);
    fgmres_z_cache_.reserve(fgmres_restart_);
    for (int n = 0; n <= fgmres_restart_; ++n)
      fgmres_v_cache_.emplace_back(make_vector());
    for (int n = 0; n < fgmres_restart_; ++n)
      fgmres_z_cache_.emplace_back(make_vector());
    fgmres_cache_gids_ = current_gids;
    fgmres_cache_compact_ = fgmres_compact_basis_;
    ++fgmres_workspace_rebuilds_;
    workspace_rebuilt = true;
  }
  std::vector<BlockVector> local_v, local_z;
  if (!fgmres_reuse_basis_) {
    local_v.reserve(fgmres_restart_ + 1);
    local_z.reserve(fgmres_restart_);
    for (int n = 0; n <= fgmres_restart_; ++n)
      local_v.emplace_back(make_vector());
    for (int n = 0; n < fgmres_restart_; ++n)
      local_z.emplace_back(make_vector());
    workspace_rebuilt = true;
  }
  std::vector<BlockVector> &v = fgmres_reuse_basis_ ? fgmres_v_cache_ : local_v;
  std::vector<BlockVector> &z = fgmres_reuse_basis_ ? fgmres_z_cache_ : local_z;
  std::size_t basis_slots = 0;
  for (const auto &basis : v)
    for (const auto &block : basis) basis_slots += block.GetSize();
  for (const auto &basis : z)
    for (const auto &block : basis) basis_slots += block.GetSize();

  BlockVector b = make_vector(), x = make_vector(), r = make_vector(), ax = make_vector();
  std::size_t work_slots = 0;
  for (const auto &block : b) work_slots += block.GetSize();
  for (const auto &block : x) work_slots += block.GetSize();
  for (const auto &block : r) work_slots += block.GetSize();
  for (const auto &block : ax) work_slots += block.GetSize();
  system.ReadRhs(b);
  copy(r,b);
  const long double bnorm = std::max(norm(b),
      static_cast<long double>(std::numeric_limits<Real>::min()));
  long double beta = norm(r);
  Real relative_residual = static_cast<Real>(beta/bnorm);
  int total_iterations = 0;
  bool breakdown = false;
  bool roundoff_accepted = false;
  long double accepted_predicted_rel = 0.0L;
  long double accepted_gap_rel = 0.0L;
  long double accepted_closure_rel = 0.0L;
  // Optional WOR-92 experiment: stop an unproductive restarted Krylov solve
  // only after independently checking the true residual against the bounded
  // inexact-Newton cap.  The default path is unchanged.
  const char *inexact_text = std::getenv("ATHENA_WOR92_INEXACT_TRUE_CAP");
  const Real inexact_cap = inexact_text != nullptr ? std::strtod(inexact_text, nullptr) : 0.0;
  const char *stagnation_text = std::getenv("ATHENA_WOR92_INEXACT_STAGNATION_RATIO");
  const Real stagnation_ratio = stagnation_text != nullptr
      ? std::strtod(stagnation_text, nullptr) : 0.0;
  const bool stagnation_enabled = std::isfinite(inexact_cap)
      && inexact_cap > fgmres_threshold_ && inexact_cap <= 1.0e-6
      && std::isfinite(stagnation_ratio)
      && stagnation_ratio > 0.0 && stagnation_ratio < 1.0;
  bool stagnation_stop = false;
  Real previous_true_residual = relative_residual;

  while (relative_residual > fgmres_threshold_
         && total_iterations < fgmres_max_iterations_) {
    const int width = std::min(fgmres_restart_,
                               fgmres_max_iterations_ - total_iterations);
    copy(v[0], r);
    scale(v[0], static_cast<Real>(1.0L/beta));
    std::vector<Real> h(static_cast<std::size_t>(width + 1)*width, 0.0);
    std::vector<Real> cs(width, 0.0), sn(width, 0.0), g(width + 1, 0.0);
    g[0] = static_cast<Real>(beta);
    int used = 0;
    for (int j = 0; j < width; ++j) {
      apply_preconditioner(v[j], z[j]);
      apply_operator(z[j], v[j+1]);
      if (fgmres_batched_reductions_) {
        std::vector<long double> products(j + 1, 0.0L);
        for (int i = 0; i <= j; ++i) products[i] = local_dot(v[j+1],v[i]);
        reduce_many(products);
        for (int i = 0; i <= j; ++i) {
          h[static_cast<std::size_t>(i)*width + j] =
              static_cast<Real>(products[i]);
          axpy(v[j+1], -h[static_cast<std::size_t>(i)*width + j], v[i]);
        }
      } else {
        for (int i = 0; i <= j; ++i) {
          h[static_cast<std::size_t>(i)*width + j] =
              static_cast<Real>(dot(v[j+1], v[i]));
          axpy(v[j+1], -h[static_cast<std::size_t>(i)*width + j], v[i]);
        }
      }
      // A second MGS pass prevents loss of orthogonality for the 1e11-scale
      // coefficient contrasts present in the RSG Schur operator.
      if (fgmres_batched_reductions_) {
        std::vector<long double> products(j + 1, 0.0L);
        for (int i = 0; i <= j; ++i) products[i] = local_dot(v[j+1],v[i]);
        reduce_many(products);
        for (int i = 0; i <= j; ++i) {
          const Real correction = static_cast<Real>(products[i]);
          h[static_cast<std::size_t>(i)*width + j] += correction;
          axpy(v[j+1], -correction, v[i]);
        }
      } else {
        for (int i = 0; i <= j; ++i) {
          const Real correction = static_cast<Real>(dot(v[j+1], v[i]));
          h[static_cast<std::size_t>(i)*width + j] += correction;
          axpy(v[j+1], -correction, v[i]);
        }
      }
      const long double hnext = norm(v[j+1]);
      h[static_cast<std::size_t>(j + 1)*width + j] = static_cast<Real>(hnext);
      if (hnext > std::numeric_limits<Real>::epsilon()*bnorm)
        scale(v[j+1], static_cast<Real>(1.0L/hnext));

      for (int i = 0; i < j; ++i) {
        const Real hij = h[static_cast<std::size_t>(i)*width + j];
        const Real hip = h[static_cast<std::size_t>(i + 1)*width + j];
        h[static_cast<std::size_t>(i)*width + j] = cs[i]*hij + sn[i]*hip;
        h[static_cast<std::size_t>(i + 1)*width + j] = -sn[i]*hij + cs[i]*hip;
      }
      const Real hjj = h[static_cast<std::size_t>(j)*width + j];
      const Real hjp = h[static_cast<std::size_t>(j + 1)*width + j];
      const Real rho = std::hypot(hjj, hjp);
      if (!(rho > 0.0) || !std::isfinite(rho)) {
        breakdown = true;
        break;
      }
      cs[j] = hjj/rho;
      sn[j] = hjp/rho;
      h[static_cast<std::size_t>(j)*width + j] = rho;
      h[static_cast<std::size_t>(j + 1)*width + j] = 0.0;
      g[j+1] = -sn[j]*g[j];
      g[j] = cs[j]*g[j];
      used = j + 1;
      ++total_iterations;
      relative_residual = std::abs(g[j+1])/static_cast<Real>(bnorm);
      if (relative_residual <= fgmres_threshold_
          || hnext <= std::numeric_limits<Real>::epsilon()*bnorm) break;
    }
    if (used == 0) {
      breakdown = true;
      break;
    }
    std::vector<Real> y(used, 0.0);
    for (int row = used - 1; row >= 0; --row) {
      Real value = g[row];
      for (int col = row + 1; col < used; ++col)
        value -= h[static_cast<std::size_t>(row)*width + col]*y[col];
      const Real diag = h[static_cast<std::size_t>(row)*width + row];
      if (!(std::abs(diag) > std::numeric_limits<Real>::min())) {
        breakdown = true;
        break;
      }
      y[row] = value/diag;
    }
    const bool audit_roundoff = fgmres_roundoff_cap_ > 0.0;
    BlockVector x_before, requested, r_before, a_requested, update_gap, a_gap;
    if (audit_roundoff) {
      x_before = make_vector(); requested = make_vector();
      r_before = make_vector(); a_requested = make_vector();
      update_gap = make_vector(); a_gap = make_vector();
      copy(x_before, x);
      copy(r_before, r);
      for (int j = 0; j < used; ++j) axpy(requested, y[j], z[j]);
    }
    for (int j = 0; j < used; ++j) axpy(x, y[j], z[j]);
    long double predicted_rel = 0.0L, amplified_gap_rel = 0.0L;
    if (audit_roundoff) {
      for (std::size_t block = 0; block < x.size(); ++block) {
        MeshBlock *pmb = static_cast<linearMG*>(vmg_[block])->pmy_block_;
        for (int k = pmb->ks; k <= pmb->ke; ++k)
          for (int j = pmb->js; j <= pmb->je; ++j)
            for (int i = pmb->is; i <= pmb->ie; ++i) {
              const long double wanted = cat(requested,block,k,j,i);
              const long double realized = static_cast<long double>(
                  cat(x,block,k,j,i)) - cat(x_before,block,k,j,i);
              at(update_gap,block,k,j,i) = static_cast<Real>(wanted-realized);
            }
      }
      apply_operator(requested, a_requested);
      apply_operator(update_gap, a_gap);
      axpy(r_before, -1.0, a_requested);
      predicted_rel = norm(r_before)/bnorm;
      amplified_gap_rel = norm(a_gap)/bnorm;
    }
    apply_operator(x, ax);
    copy(r,b);
    axpy(r, -1.0, ax);
    beta = norm(r);
    relative_residual = static_cast<Real>(beta/bnorm);
    if (audit_roundoff && !breakdown && std::isfinite(relative_residual)) {
      BlockVector closure = make_vector();
      copy(closure, r);
      axpy(closure, -1.0, r_before);
      axpy(closure, -1.0, a_gap);
      const long double closure_rel = norm(closure)/bnorm;
      const bool projected_ok = std::abs(g[used])/bnorm <= fgmres_threshold_;
      if (relative_residual > fgmres_threshold_
          && relative_residual <= fgmres_roundoff_cap_
          && projected_ok && predicted_rel <= fgmres_threshold_
          && amplified_gap_rel >= 0.5L*relative_residual
          && closure_rel <= 0.25L*relative_residual
          && std::isfinite(predicted_rel)
          && std::isfinite(amplified_gap_rel)
          && std::isfinite(closure_rel)) {
        roundoff_accepted = true;
        accepted_predicted_rel = predicted_rel;
        accepted_gap_rel = amplified_gap_rel;
        accepted_closure_rel = closure_rel;
      }
    }
    if (stagnation_enabled && !breakdown) {
      const Real progress_ratio = relative_residual/previous_true_residual;
      if (Globals::my_rank == 0) {
        std::cout << "[LINEAR_FGMRES_RESTART] iterations=" << total_iterations
                  << " true_relative_residual=" << relative_residual
                  << " progress_ratio=" << progress_ratio
                  << " inexact_cap=" << inexact_cap
                  << " stagnation_ratio=" << stagnation_ratio << std::endl;
      }
      // A slow restart alone is not sufficient: the true residual must
      // already meet the explicit inexact limit before Newton sees it.
      stagnation_stop = total_iterations > width
          && relative_residual > fgmres_threshold_
          && relative_residual <= inexact_cap
          && progress_ratio >= stagnation_ratio;
      previous_true_residual = relative_residual;
    }
    if (breakdown) break;
    if (roundoff_accepted) break;
    if (stagnation_stop) break;
  }
  Real componentwise_backward_error_max = 0.0;
  if (fgmres_backward_error_diagnostics_ || fgmres_precision_floor_factor_ > 0.0) {
    // At an AMR face the ghost correction is interpolated, so this measures
    // the local stencil rather than an assembled global-matrix row.
    apply_operator(x, ax);
    copy(r, b);
    axpy(r, -1.0, ax);
    for (std::size_t block = 0; block < x.size(); ++block) {
      linearMG *pmg = static_cast<linearMG*>(vmg_[block]);
      MeshBlock *pmb = pmg->pmy_block_;
      const AthenaArray<Real> &delta = pmg->pnr_->delta_u_;
      const AthenaArray<Real> &coeff = pmg->pnr_->coeff_;
      const Real fac = dt_/SQR(pmb->pcoord->dx1f(pmb->is));
      for (int k = pmb->ks; k <= pmb->ke; ++k)
        for (int j = pmb->js; j <= pmb->je; ++j)
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            const Real denominator = std::abs(cat(b,block,k,j,i))
                + std::abs((fac*coeff(linearSolver::DCCF,k,j,i)
                            + coeff(linearSolver::DCCS,k,j,i))*delta(k,j,i))
                + std::abs((fac*coeff(linearSolver::DXMF,k,j,i)
                            + coeff(linearSolver::DXMS,k,j,i))*delta(k,j,i-1))
                + std::abs((fac*coeff(linearSolver::DXPF,k,j,i)
                            + coeff(linearSolver::DXPS,k,j,i))*delta(k,j,i+1))
                + std::abs((fac*coeff(linearSolver::DYMF,k,j,i)
                            + coeff(linearSolver::DYMS,k,j,i))*delta(k,ActiveJ(delta,j-1),i))
                + std::abs((fac*coeff(linearSolver::DYPF,k,j,i)
                            + coeff(linearSolver::DYPS,k,j,i))*delta(k,ActiveJ(delta,j+1),i))
                + std::abs((fac*coeff(linearSolver::DZMF,k,j,i)
                            + coeff(linearSolver::DZMS,k,j,i))*delta(ActiveK(delta,k-1),j,i))
                + std::abs((fac*coeff(linearSolver::DZPF,k,j,i)
                            + coeff(linearSolver::DZPS,k,j,i))*delta(ActiveK(delta,k+1),j,i));
            const Real residual = std::abs(cat(r,block,k,j,i));
            const Real eta = denominator > 0.0 ? residual/denominator
                : (residual == 0.0 ? 0.0 : std::numeric_limits<Real>::infinity());
            componentwise_backward_error_max = std::max(
                componentwise_backward_error_max, eta);
          }
    }
#ifdef MPI_PARALLEL
    MPI_Allreduce(MPI_IN_PLACE, &componentwise_backward_error_max, 1,
                  MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  }
  const bool precision_floor_accept = !breakdown
      && fgmres_precision_floor_factor_ > 0.0
      && std::isfinite(relative_residual)
      && relative_residual > fgmres_threshold_
      && componentwise_backward_error_max
          <= fgmres_precision_floor_factor_*std::numeric_limits<Real>::epsilon();
  const bool inexact_accept = !breakdown && std::isfinite(relative_residual)
      && std::isfinite(inexact_cap) && inexact_cap > fgmres_threshold_
      && inexact_cap <= 1.0e-6 && relative_residual <= inexact_cap;
  system.StoreCorrection(x);
  if (Globals::my_rank == 0) {
    std::cout << "[LINEAR_FGMRES] iterations=" << total_iterations
              << " relative_residual=" << relative_residual
              << " target=" << fgmres_threshold_
              << " restart=" << fgmres_restart_
              << " preconditioner=" << solver_->Preconditioner()->Name()
              << " mg_vcycles=" << fgmres_mg_vcycles_
              << " compact=" << fgmres_compact_basis_
              << " reuse=" << fgmres_reuse_basis_
              << " batched_reductions=" << fgmres_batched_reductions_
              << " reduction_calls=" << vector_ops.ReductionCalls()
              << " basis_bytes=" << basis_slots*sizeof(Real)
              << " workspace_bytes=" << (basis_slots + work_slots)*sizeof(Real)
              << " workspace_rebuilt=" << workspace_rebuilt
              << " workspace_rebuilds=" << fgmres_workspace_rebuilds_
              << " precision_floor_accept=" << precision_floor_accept
              << " inexact_accept=" << inexact_accept
              << " inexact_cap=" << inexact_cap
              << " stagnation_stop=" << stagnation_stop
              << " roundoff_accepted=" << roundoff_accepted
              << " roundoff_cap=" << fgmres_roundoff_cap_
              << " roundoff_predicted_rel=" << accepted_predicted_rel
              << " roundoff_gap_rel=" << accepted_gap_rel
              << " roundoff_closure_rel=" << accepted_closure_rel
              << " breakdown=" << breakdown << std::endl;
    if (fgmres_backward_error_diagnostics_)
      std::cout << "[LINEAR_FGMRES_BACKWARD] local_stencil_eta_max="
                << componentwise_backward_error_max
                << " note=AMR_ghosts_are_interpolated" << std::endl;
  }
  if (breakdown || (!(relative_residual <= fgmres_threshold_)
                    && !precision_floor_accept && !inexact_accept
                    && !roundoff_accepted)
      || !std::isfinite(relative_residual)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in linearMGDriver::SolveFGMRES" << std::endl
        << "FGMRES did not reach its requested relative residual: iterations="
        << total_iterations << ", relative_residual=" << relative_residual
        << ", target=" << fgmres_threshold_ << ", breakdown=" << breakdown
        << "." << std::endl;
    ATHENA_ERROR(msg);
  }
}

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
// WOR-199: opt-in uniform-grid bridge for the actual NR-FLD Schur operator.
// Local owned cells are packed in vmg_ order; the correction boundary task
// supplies ghosts before each matrix-free stencil application. No Lis object
// escapes this solve.
LIS_INT linearMGDriver::LisMgCreate(LIS_SOLVER solver, LIS_PRECON precon) {
  void *opaque = nullptr;
  const LIS_INT err = lis_matrix_get_user_data(solver->A, &opaque);
  if (err || opaque == nullptr) LisCallbackAbort("MG user data unavailable");
  const LIS_INT set_err = lis_precon_set_user_data(precon, opaque);
  if (set_err) LisCallbackAbort("MG user data registration failed");
  return LIS_SUCCESS;
}

LIS_INT linearMGDriver::LisMgApply(LIS_SOLVER solver, LIS_VECTOR rhs,
                                    LIS_VECTOR correction) {
  void *opaque = nullptr;
  const LIS_INT err = lis_precon_get_user_data(solver->precon, &opaque);
  if (err || opaque == nullptr) LisCallbackAbort("MG preconditioner data unavailable");
  LisUserContext *ctx = static_cast<LisUserContext*>(opaque);
  linearMGDriver *driver = ctx->driver;
  if (rhs->n != ctx->local_size || correction->n != rhs->n) {
    LisCallbackAbort("MG vector size mismatch");
  }

  // Match SolveFGMRES's V-cycle preconditioner state reset on each call.
  driver->current_level_ = driver->fmglevel_ = driver->ntotallevel_ - 1;
  driver->mgroot_->current_level_ = driver->nrootlevel_ - 1;
  int q = 0;
  for (linearMG *pmg : ctx->blocks) {
    MeshBlock *block = pmg->pmy_block_;
    pmg->current_level_ = pmg->nlevel_ - 1;
    pmg->u_[pmg->current_level_].ZeroClear();
    pmg->src_[pmg->current_level_].ZeroClear();
    const int ngh = pmg->ngh_;
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          const Real value = rhs->value[q++];
          if (!std::isfinite(value)) LisCallbackAbort("nonfinite MG input");
          pmg->src_[pmg->current_level_](0,k-block->ks+ngh,j-block->js+ngh,
                                          i-block->is+ngh) = value;
        }
  }
  try {
    driver->stage_diagnostics_active_ = false;
    for (int cycle = 0; cycle < driver->fgmres_mg_vcycles_; ++cycle) {
      driver->SolveVCycle(driver->npresmooth_, driver->npostsmooth_);
    }
  } catch (...) {
    LisCallbackAbort("MG V-cycle exception");
  }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
  const char *fault_rank = std::getenv("NRFLD_LIS_TEST_PRECON_FAIL_RANK");
  if (fault_rank != nullptr && std::atoi(fault_rank) == Globals::my_rank) {
    LisCallbackAbort("injected post-V-cycle fault");
  }
#endif
  q = 0;
  for (linearMG *pmg : ctx->blocks) {
    MeshBlock *block = pmg->pmy_block_;
    const int ngh = pmg->ngh_;
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          const Real value = pmg->u_[pmg->current_level_](
              0,k-block->ks+ngh,j-block->js+ngh,i-block->is+ngh);
          if (!std::isfinite(value)) LisCallbackAbort("nonfinite MG output");
          correction->value[q++] = value;
        }
  }
  ++ctx->preconditioner_calls;
  return LIS_SUCCESS;
}

void linearMGDriver::SolveLisUser(int stage) {
  static_assert(sizeof(Real) == sizeof(double),
                "The experimental Lis USER adapter requires double precision");
  LIS_ABI_INFO client_abi{}, linked_abi{};
  lis_abi_get_client_info(&client_abi);
  if (lis_abi_get_info(&linked_abi,sizeof(linked_abi)) != LIS_ABI_SUCCESS
      || !lis_abi_is_layout_compatible(&linked_abi,sizeof(linked_abi),
                                       &client_abi,sizeof(client_abi),
                                       LIS_ABI_LAYOUT_FLAGS)) {
    std::stringstream msg;
    msg << "Lis include/library ABI mismatch in experimental NR-FLD adapter.";
    ATHENA_ERROR(msg);
  }
  if (lis_preconditioner_ == "mg_vcycle" && fgmres_mg_vcycles_ < 1) {
    std::stringstream msg;
    msg << "nrfld/fgmres_mg_vcycles must be positive for Lis mg_vcycle.";
    ATHENA_ERROR(msg);
  }
  const bool local_invalid = pmy_mesh_->nblocal < 1
      || (pmy_mesh_->multilevel
          && (!lis_allow_static_amr_
              || (pmy_mesh_->adaptive && !lis_allow_adaptive_amr_)))
      || vmg_.size() != static_cast<std::size_t>(pmy_mesh_->nblocal)
#ifndef NRFLD_LIS_MPI
      || pmy_mesh_->nbtotal != 1
#endif
      ;
  int any_invalid = local_invalid ? 1 : 0;
#ifdef NRFLD_LIS_MPI
  // All ranks must reject an unsupported layout before any rank enters Lis.
  const int rank_invalid = any_invalid;
  MPI_Allreduce(&rank_invalid,&any_invalid,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
#endif
  if (any_invalid) {
    std::stringstream msg;
    msg << "nrfld/linear_solver=lis_user requires at least one local MeshBlock; "
        << "static multilevel needs nrfld/lis_allow_static_amr=true, "
        << "and adaptive refinement additionally needs "
        << "nrfld/lis_allow_adaptive_amr=true.";
    LisConfigurationError(msg.str());
  }
  LisUserContext context{this,{}, {},0,stage,0};
  for (Multigrid *base : vmg_) {
    linearMG *pmg = static_cast<linearMG*>(base);
    MeshBlock *pmb = pmg->pmy_block_;
    const std::int64_t cells = static_cast<std::int64_t>(pmb->ie-pmb->is+1)
                             * (pmb->je-pmb->js+1)*(pmb->ke-pmb->ks+1);
    if (cells > std::numeric_limits<LIS_INT>::max()-context.local_size) {
      std::stringstream msg;
      msg << "Lis local owned-cell count exceeds the configured LIS_INT range.";
      ATHENA_ERROR(msg);
    }
    context.blocks.push_back(pmg);
    context.factors.push_back(dt_/SQR(pmb->pcoord->dx1f(pmb->is)));
    context.local_size += static_cast<LIS_INT>(cells);
  }
  const LIS_INT n = context.local_size;
  const bool csr_matrix = lis_matrix_format_ == "csr";
#ifdef NRFLD_LIS_MPI
  if (lis_preconditioner_ == "saamg") {
    // Lis 2.1.26's Fortran SA-AMG timer treats an MPI_Wtime() value of zero
    // as an unset start time.  Open MPI returns zero on its first call.
    // Initialize that clock before Lis enters the SA-AMG setup.
    MPI_Wtime();
  }
#endif
  std::vector<int> root_gid_by_flat;
  if (csr_matrix) {
    // A direct seven-point CSR row is exact only on a uniform periodic mesh.
    // This gate keeps coarse/fine transfers and physical boundary stencils in
    // Athena++'s matrix-free path until they have a separate row audit.
    const int bx = pmy_mesh_->block_size.nx1;
    const int by = pmy_mesh_->block_size.nx2;
    const int bz = pmy_mesh_->block_size.nx3;
    const std::int64_t cells_per_block = static_cast<std::int64_t>(bx)*by*bz;
    const std::int64_t root_blocks = static_cast<std::int64_t>(
        pmy_mesh_->nrbx1)*pmy_mesh_->nrbx2*pmy_mesh_->nrbx3;
    bool invalid = pmy_mesh_->multilevel || bx < 3
        || (pmy_mesh_->mesh_size.nx2 > 1 && by < 3)
        || (pmy_mesh_->mesh_size.nx3 > 1 && bz < 3)
        || root_blocks != pmy_mesh_->nbtotal
        || root_blocks*cells_per_block > std::numeric_limits<LIS_INT>::max();
    for (int face = 0; face < 6; ++face)
      invalid = invalid || pmy_mesh_->mesh_bcs[face] != BoundaryFlag::periodic;
    if (!invalid) {
      root_gid_by_flat.assign(pmy_mesh_->nbtotal,-1);
      for (int gid = 0; gid < pmy_mesh_->nbtotal; ++gid) {
        const LogicalLocation &loc = pmy_mesh_->loclist[gid];
        if (loc.level != pmy_mesh_->root_level || loc.lx1 < 0 || loc.lx2 < 0
            || loc.lx3 < 0 || loc.lx1 >= pmy_mesh_->nrbx1
            || loc.lx2 >= pmy_mesh_->nrbx2 || loc.lx3 >= pmy_mesh_->nrbx3) {
          invalid = true;
          break;
        }
        const std::int64_t flat =
            (loc.lx3*pmy_mesh_->nrbx2+loc.lx2)*pmy_mesh_->nrbx1+loc.lx1;
        if (root_gid_by_flat[flat] != -1) {invalid = true; break;}
        root_gid_by_flat[flat] = gid;
      }
      for (int gid : root_gid_by_flat) invalid = invalid || gid < 0;
      for (std::size_t block = 0; block < context.blocks.size(); ++block) {
        MeshBlock *pmb = context.blocks[block]->pmy_block_;
        invalid = invalid || pmb->gid != pmy_mesh_->nslist[Globals::my_rank]
                                     + static_cast<int>(block)
            || pmb->block_size.nx1 != bx || pmb->block_size.nx2 != by
            || pmb->block_size.nx3 != bz;
      }
    }
#ifdef NRFLD_LIS_MPI
    const int local_invalid_csr = invalid ? 1 : 0;
    int any_invalid_csr = 0;
    MPI_Allreduce(&local_invalid_csr,&any_invalid_csr,1,MPI_INT,MPI_MAX,
                  MPI_COMM_WORLD);
    invalid = any_invalid_csr != 0;
#endif
    if (invalid) LisConfigurationError(
        "Lis CSR experiment requires uniform periodic root blocks, "
        "contiguous rank-owned GIDs, and a supported global LIS_INT range.");
  }

  auto matvec = [](void *opaque, const LIS_SCALAR *x, LIS_SCALAR *y) -> LIS_INT {
    LisUserContext *ctx = static_cast<LisUserContext*>(opaque);
    int q = 0;
    for (linearMG *pmg : ctx->blocks) {
      MeshBlock *block = pmg->pmy_block_;
      NewtonRaphson *nr = pmg->pnr_;
      AthenaArray<Real> &delta = nr->delta_u_;
      delta.ZeroClear();
      nr->coarse_delta_u_.ZeroClear();
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i) {
            const Real value = x[q++];
            if (!std::isfinite(value)) LisCallbackAbort("nonfinite USER matvec input");
            delta(k,j,i) = value;
          }
    }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
    const char *pre_boundary_fault = std::getenv(
        "NRFLD_LIS_TEST_PRE_BOUNDARY_FAIL_RANK");
    if (pre_boundary_fault != nullptr
        && std::atoi(pre_boundary_fault) == Globals::my_rank) {
      LisCallbackAbort("injected pre-boundary matvec fault");
    }
#endif
    try {
      ctx->driver->linmgtlist_->DoTaskListOneStage(ctx->driver->pmy_mesh_,
                                                   ctx->stage);
    } catch (...) {
      LisCallbackAbort("correction boundary task exception");
    }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
    const char *fault_rank = std::getenv("NRFLD_LIS_TEST_MATVEC_FAIL_RANK");
    if (fault_rank != nullptr && std::atoi(fault_rank) == Globals::my_rank) {
      LisCallbackAbort("injected post-boundary matvec fault");
    }
#endif
    q = 0;
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
    const char *nonfinite_rank = std::getenv("NRFLD_LIS_TEST_NAN_MATVEC_RANK");
    const bool inject_nonfinite = nonfinite_rank != nullptr
        && std::atoi(nonfinite_rank) == Globals::my_rank;
#endif
    for (std::size_t block_index = 0; block_index < ctx->blocks.size(); ++block_index) {
      linearMG *pmg = ctx->blocks[block_index];
      MeshBlock *block = pmg->pmy_block_;
      NewtonRaphson *nr = pmg->pnr_;
      const AthenaArray<Real> &delta = nr->delta_u_;
      const AthenaArray<Real> &c = nr->coeff_;
      const Real fac = ctx->factors[block_index];
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i) {
            Real value = SchurStencil::Apply(c,delta,fac,k,j,i);
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
            if (inject_nonfinite && q == 0) {
              value = std::numeric_limits<Real>::quiet_NaN();
            }
#endif
            if (!std::isfinite(value)) LisCallbackAbort("nonfinite USER matvec output");
            y[q++] = value;
          }
    }
    return LIS_SUCCESS;
  };
  auto diagonal = [](void *opaque, LIS_SCALAR *d) -> LIS_INT {
    LisUserContext *ctx = static_cast<LisUserContext*>(opaque);
    int q = 0;
    for (std::size_t block_index = 0; block_index < ctx->blocks.size(); ++block_index) {
      linearMG *pmg = ctx->blocks[block_index];
      MeshBlock *block = pmg->pmy_block_;
      const AthenaArray<Real> &c = pmg->pnr_->coeff_;
      const Real fac = ctx->factors[block_index];
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i) {
            const Real value = SchurStencil::Diagonal(c,fac,k,j,i);
            if (!std::isfinite(value)) LisCallbackAbort("nonfinite USER diagonal");
            d[q++] = value;
          }
    }
    return LIS_SUCCESS;
  };

  const bool lis_timing = std::getenv("ATHENA_NRFLD_LIS_TIMING") != nullptr;
  const auto bridge_start = std::chrono::steady_clock::now();
  int lis_argc = 0;
  char **lis_argv = nullptr;
#ifdef NRFLD_LIS_MPI
  // Athena++ owns MPI_Init/MPI_Finalize. Lis 2.1.26 otherwise finalizes MPI.
  lis_do_not_handle_mpi();
#endif
  LIS_INT err = lis_initialize(&lis_argc,&lis_argv);
  if (!err) err = RegisterSchurLisPreconditioner(solver_->Preconditioner()->Name());
  LIS_MATRIX A = nullptr;
  LIS_VECTOR b = nullptr, x = nullptr;
  LIS_SOLVER solver = nullptr;
  if (!err) err = lis_matrix_create(LIS_COMM_WORLD,&A);
  if (!err) err = lis_matrix_set_size(A,n,
#ifdef NRFLD_LIS_MPI
                                      0);
#else
                                      n);
#endif
  const auto csr_start = std::chrono::steady_clock::now();
  if (csr_matrix && !err) {
    const int bx = pmy_mesh_->block_size.nx1;
    const int by = pmy_mesh_->block_size.nx2;
    const int bz = pmy_mesh_->block_size.nx3;
    const LIS_INT cells_per_block = bx*by*bz;
    const int nx = pmy_mesh_->mesh_size.nx1;
    const int ny = pmy_mesh_->mesh_size.nx2;
    const int nz = pmy_mesh_->mesh_size.nx3;
    auto column = [&](int gi, int gj, int gk) -> LIS_INT {
      if (gi < 0) gi += nx;
      if (gi >= nx) gi -= nx;
      if (gj < 0) gj += ny;
      if (gj >= ny) gj -= ny;
      if (gk < 0) gk += nz;
      if (gk >= nz) gk -= nz;
      const int flat = ((gk/bz)*pmy_mesh_->nrbx2+gj/by)*pmy_mesh_->nrbx1+gi/bx;
      const int gid = root_gid_by_flat[flat];
      return gid*cells_per_block + ((gk%bz)*by+gj%by)*bx+gi%bx;
    };
    auto add = [&](LIS_INT row, LIS_INT col, Real value) {
      if (!err && value != 0.0)
        err = lis_matrix_set_value(LIS_INS_VALUE,row,col,value,A);
    };
    for (std::size_t block_index = 0; block_index < context.blocks.size(); ++block_index) {
      linearMG *pmg = context.blocks[block_index];
      MeshBlock *block = pmg->pmy_block_;
      const LogicalLocation &loc = block->loc;
      const AthenaArray<Real> &c = pmg->pnr_->coeff_;
      const Real fac = context.factors[block_index];
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i) {
            const int gi = loc.lx1*bx+i-block->is;
            const int gj = loc.lx2*by+j-block->js;
            const int gk = loc.lx3*bz+k-block->ks;
            const LIS_INT row = block->gid*cells_per_block
                + ((k-block->ks)*by+j-block->js)*bx+i-block->is;
            add(row,column(gi,gj,gk),
                fac*c(linearSolver::DCCF,k,j,i)+c(linearSolver::DCCS,k,j,i));
            add(row,column(gi-1,gj,gk),
                fac*c(linearSolver::DXMF,k,j,i)+c(linearSolver::DXMS,k,j,i));
            add(row,column(gi+1,gj,gk),
                fac*c(linearSolver::DXPF,k,j,i)+c(linearSolver::DXPS,k,j,i));
            add(row,column(gi,gj-1,gk),
                fac*c(linearSolver::DYMF,k,j,i)+c(linearSolver::DYMS,k,j,i));
            add(row,column(gi,gj+1,gk),
                fac*c(linearSolver::DYPF,k,j,i)+c(linearSolver::DYPS,k,j,i));
            add(row,column(gi,gj,gk-1),
                fac*c(linearSolver::DZMF,k,j,i)+c(linearSolver::DZMS,k,j,i));
            add(row,column(gi,gj,gk+1),
                fac*c(linearSolver::DZPF,k,j,i)+c(linearSolver::DZPS,k,j,i));
          }
    }
#ifdef NRFLD_LIS_MPI
    const int local_insert_failed = err != LIS_SUCCESS;
    int any_insert_failed = 0;
    MPI_Allreduce(&local_insert_failed,&any_insert_failed,1,MPI_INT,MPI_MAX,
                  MPI_COMM_WORLD);
    if (any_insert_failed && !err) err = LIS_FAILS;
#endif
    if (!err) err = lis_matrix_assemble(A);
  } else {
    if (!err) err = lis_matrix_set_user(A,&context,matvec,nullptr);
    if (!err) err = lis_matrix_set_user_diagonal(A,diagonal);
  }
  const double csr_assembly_seconds = csr_matrix
      ? std::chrono::duration<double>(std::chrono::steady_clock::now()-csr_start).count()
      : 0.0;
  if (!err) err = lis_vector_duplicate(A,&b);
  if (!err) err = lis_vector_duplicate(A,&x);
  double csr_operator_gap = 0.0;
  if (csr_matrix) {
    // Verify the assembled operator against Athena++'s matrix-free action
    // for every refreshed Newton–Schur matrix before using its factors.
#ifdef NRFLD_LIS_MPI
    int local_failed = err != LIS_SUCCESS, any_failed = 0;
    MPI_Allreduce(&local_failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (any_failed && !err) err = LIS_FAILS;
#endif
    LIS_VECTOR ycsr = nullptr;
    if (!err) err = lis_vector_duplicate(A,&ycsr);
#ifdef NRFLD_LIS_MPI
    local_failed = err != LIS_SUCCESS;
    MPI_Allreduce(&local_failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (any_failed && !err) err = LIS_FAILS;
#endif
    if (!err) {
      const std::int64_t row_start = static_cast<std::int64_t>(
          pmy_mesh_->nslist[Globals::my_rank])*pmy_mesh_->block_size.nx1
          *pmy_mesh_->block_size.nx2*pmy_mesh_->block_size.nx3;
      for (int q = 0; q < n; ++q) {
        const double row = static_cast<double>(row_start+q+1);
        x->value[q] = std::sin(0.013*row)+0.5*std::cos(0.017*row);
      }
      err = lis_matvec(A,x,ycsr);
    }
#ifdef NRFLD_LIS_MPI
    local_failed = err != LIS_SUCCESS;
    MPI_Allreduce(&local_failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (any_failed && !err) err = LIS_FAILS;
#endif
    if (!err) {
      std::vector<LIS_SCALAR> reference(n);
      err = matvec(&context,x->value,reference.data());
      double local_difference = 0.0, local_scale = 0.0;
      for (int q = 0; q < n; ++q) {
        local_difference = std::max(local_difference,
            std::abs(reference[q]-ycsr->value[q]));
        local_scale = std::max(local_scale,std::abs(reference[q]));
      }
#ifdef NRFLD_LIS_MPI
      double global[2] = {};
      const double local[2] = {local_difference,local_scale};
      MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
      local_difference = global[0];
      local_scale = global[1];
#endif
      csr_operator_gap = local_difference/std::max(1.0,local_scale);
      if (!std::isfinite(csr_operator_gap) || csr_operator_gap > 1.0e-10)
        LisConfigurationError("Lis CSR row action differs from NR-FLD matrix-free action.");
    }
    if (ycsr) lis_vector_destroy(ycsr);
  }
  if (!err) err = lis_solver_create(&solver);
  if (!err) {
    int q = 0;
    for (linearMG *pmg : context.blocks) {
      MeshBlock *block = pmg->pmy_block_;
      const AthenaArray<Real> &src = pmg->pnr_->src_;
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i) {
            const Real value = src(k,j,i);
            if (!std::isfinite(value)) LisCallbackAbort("nonfinite Schur RHS");
            b->value[q++] = value;
          }
    }
    lis_vector_set_all(0.0,x);
    std::stringstream opts;
    opts << "-i " << lis_method_ << " -p "
         << SchurLisPreconditionerType(solver_->Preconditioner()->Name())
         << " -tol " << fgmres_threshold_
         << " -maxiter " << fgmres_max_iterations_
         << " -restart " << fgmres_restart_
         << " -ell 2 -irestart 2"
         << " -scale none -initx_zeros true -print none";
    if (lis_preconditioner_ == "saamg") opts << " -saamg_unsym true";
    std::string options = opts.str();
    err = lis_solver_set_option(&options[0],solver);
  }
#ifdef NRFLD_LIS_MPI
  int local_setup_failed = err != LIS_SUCCESS;
  int any_setup_failed = 0;
  MPI_Allreduce(&local_setup_failed,&any_setup_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if (any_setup_failed && !err) err = LIS_FAILS;
#endif
  const auto start = std::chrono::steady_clock::now();
  const double setup_seconds = std::chrono::duration<double>(
      start-bridge_start).count();
  if (!err) err = lis_solve(A,b,x,solver);
  const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now()-start).count();
  LIS_INT status = err, iterations = -1;
  LIS_REAL reported = std::numeric_limits<LIS_REAL>::quiet_NaN();
  double preconditioner_seconds = 0.0;
  if (!err) {
    lis_solver_get_status(solver,&status);
    lis_solver_get_iter(solver,&iterations);
    lis_solver_get_residualnorm(solver,&reported);
    if (lis_timing) {
      double lis_time = 0.0;
      lis_solver_get_timeex(solver,&lis_time,nullptr,&preconditioner_seconds,
                            nullptr,nullptr);
    }
  }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
  // Test-only fault after Lis's collective solve, before Athena's status vote.
  // This exercises one-rank failure propagation without risking a callback
  // failure in the middle of unmatched MPI collectives.
  const char *injected_rank = std::getenv("NRFLD_LIS_TEST_POSTSOLVE_FAIL_RANK");
  if (injected_rank != nullptr && std::atoi(injected_rank) == Globals::my_rank) {
    status = LIS_FAILS;
  }
#endif
#ifdef NRFLD_LIS_MPI
  int local_solve_failed = err != LIS_SUCCESS || status != LIS_SUCCESS;
  int any_solve_failed = 0;
  MPI_Allreduce(&local_solve_failed,&any_solve_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if (any_solve_failed && !local_solve_failed) status = LIS_FAILS;
#endif
  // A breakdown or iteration limit can still leave a finite iterate.  Measure
  // its independent residual before rejecting it so the failure log shows
  // whether Lis's recursive residual drifted from the actual Schur residual.
  bool can_check_residual = !err && x != nullptr
      && (status == LIS_SUCCESS || status == LIS_BREAKDOWN
          || status == LIS_MAXITER);
  if (can_check_residual) {
    for (int q = 0; q < n; ++q) {
      if (!std::isfinite(x->value[q])) {
        can_check_residual = false;
        break;
      }
    }
  }
#ifdef NRFLD_LIS_MPI
  int local_can_check = can_check_residual ? 1 : 0;
  int all_can_check = 0;
  MPI_Allreduce(&local_can_check,&all_can_check,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
  can_check_residual = all_can_check != 0;
#endif
  long double b2 = 0.0L, r2 = 0.0L;
  if (can_check_residual) {
    std::vector<LIS_SCALAR> ax(n,0.0);
    err = matvec(&context,x->value,ax.data());
    for (int q = 0; q < n; ++q) {
      b2 += static_cast<long double>(b->value[q])*b->value[q];
      const long double r = static_cast<long double>(b->value[q])-ax[q];
      r2 += r*r;
    }
  }
#ifdef NRFLD_LIS_MPI
  if (can_check_residual) {
    int local_matvec_failed = err != LIS_SUCCESS;
    int any_matvec_failed = 0;
    MPI_Allreduce(&local_matvec_failed,&any_matvec_failed,1,MPI_INT,MPI_MAX,
                  MPI_COMM_WORLD);
    if (any_matvec_failed && !err) err = LIS_FAILS;
  }
  if (!err) {
    long double local_norms[2] = {b2,r2}, global_norms[2] = {};
    MPI_Allreduce(local_norms,global_norms,2,MPI_LONG_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    b2 = global_norms[0];
    r2 = global_norms[1];
  }
#endif
  const double true_rel = (!can_check_residual || err)
      ? std::numeric_limits<double>::quiet_NaN()
      : (b2 > 0.0L ? std::sqrt(r2/b2) : std::sqrt(r2));
  rusage usage{};
  getrusage(RUSAGE_SELF,&usage);
  double reported_seconds = seconds;
  double reported_rss_mib = usage.ru_maxrss/1024.0;
  double reported_csr_assembly_seconds = csr_assembly_seconds;
#ifdef NRFLD_LIS_MPI
  MPI_Allreduce(&seconds,&reported_seconds,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  const double local_rss_mib = reported_rss_mib;
  MPI_Allreduce(&local_rss_mib,&reported_rss_mib,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if (csr_matrix) {
    MPI_Allreduce(&csr_assembly_seconds,&reported_csr_assembly_seconds,1,
                  MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  }
#endif
  if (Globals::my_rank == 0) std::cout << "[LINEAR_LIS_USER] method=" << lis_method_
            << " preconditioner=" << lis_preconditioner_
            << " status=" << status << " iterations=" << iterations
            << " reported_residual=" << reported
            << " true_relative_residual=" << true_rel
            << " seconds=" << reported_seconds
            << " peak_rss_mib=" << reported_rss_mib << std::endl;
  if (csr_matrix && Globals::my_rank == 0)
    std::cout << "[LINEAR_LIS_CSR] assembly_seconds="
              << reported_csr_assembly_seconds
              << " operator_gap=" << csr_operator_gap
              << " nnz_global=" << static_cast<std::int64_t>(pmy_mesh_->nbtotal)
                                  *pmy_mesh_->block_size.nx1
                                  *pmy_mesh_->block_size.nx2
                                  *pmy_mesh_->block_size.nx3*7
              << std::endl;
  if (lis_preconditioner_ == "mg_vcycle") {
    if (Globals::my_rank == 0) std::cout << "[LINEAR_LIS_MG] preconditioner_calls="
              << context.preconditioner_calls
              << " vcycles_per_call=" << fgmres_mg_vcycles_ << std::endl;
  }
  const bool success = !err && status == LIS_SUCCESS
      && std::isfinite(true_rel) && true_rel <= fgmres_threshold_;
  if (success) {
    int q = 0;
    for (linearMG *pmg : context.blocks) {
      MeshBlock *block = pmg->pmy_block_;
      AthenaArray<Real> &delta = pmg->pnr_->delta_u_;
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i)
            delta(k,j,i) = x->value[q++];
    }
  }
  if (solver) lis_solver_destroy(solver);
  if (x) lis_vector_destroy(x);
  if (b) lis_vector_destroy(b);
  if (A) lis_matrix_destroy(A);
  lis_finalize();
  if (lis_timing) {
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now()-bridge_start).count();
    double local[4] = {setup_seconds, seconds, preconditioner_seconds,
                       total_seconds-setup_seconds-seconds};
    double rank_max[4] = {};
#ifdef NRFLD_LIS_MPI
    MPI_Allreduce(local,rank_max,4,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#else
    std::copy(local,local+4,rank_max);
#endif
    if (Globals::my_rank == 0) {
      std::cout << "[LINEAR_LIS_PHASES] setup=" << rank_max[0]
                << " solve=" << rank_max[1]
                << " preconditioner=" << rank_max[2]
                << " post_solve=" << rank_max[3] << std::endl;
    }
  }
  if (!success) {
    std::stringstream msg;
    msg << "Lis USER solve failed: API=" << err << " status=" << status
        << " true_relative_residual=" << true_rel;
    ATHENA_ERROR(msg);
  }
}
#endif

void linearMGDriver::SolveMG() {
  if (smoothing_only_) {
    // The NR globalization fallback must not use any coarse-grid correction.
    // Preserve its neutral correction and the common post-solve handoff.
#pragma omp parallel for num_threads(nthreads_)
    for (auto itr = vmg_.begin(); itr < vmg_.end(); ++itr) {
      linearMG *pmg = static_cast<linearMG*>(*itr);
      pmg->pnr_->delta_u_.ZeroClear();
    }
  } else if (mode_ == 0) {
    SolveFMGCycle();
  } else {
    // Several NR-FLD inputs use threshold=0 and niteration>=0 for a fixed
    // number of V-cycles.  Preserve that stopping rule.
    if (eps_ > 0.0 || (eps_ == 0.0 && niter_ < 0)) {
      SolveIterative();
    } else {
      SolveIterativeFixedTimes();
    }
  }
}

void linearMGDriver::Solve(int stage, Real dt) {
  // std::cout << "In linearMGDriver::Solve()" << std::endl;
  dt_ = dt;
  // Construct the linearMG array
  vmg_.clear();
  for (int i = 0; i < pmy_mesh_->nblocal; ++i)
    vmg_.push_back(pmy_mesh_->my_blocks(i)->pnr->plmg_);
  // The implicit q*v.grad(Er) Schur coefficients vary with the local
  // matter/radiation Jacobian, so the full nonsymmetric matrix must be
  // refreshed at each Newton iteration.
  const FLD *mixed_fld = vmg_.empty() ? nullptr
      : static_cast<linearMG*>(vmg_.front())->pmy_block_->prfld;
  const bool mixed_implicit = mixed_fld != nullptr
      && mixed_fld->MixedFrameCoupled();
  // Fine-grid Krylov and its MeshBlock correction boundaries do not need the
  // MG hierarchy unless the selected solver/preconditioner (or an MG-based
  // diagnostic) actually uses it.
  const bool prepare_multigrid = NeedsMultigridStorage();

  // Load the MG hierarchy only for a consumer that needs it.  The Newton
  // source, coefficients and correction remain in their MeshBlock arrays.
  if (prepare_multigrid) {
  #pragma omp parallel for num_threads(nthreads_)
    for (auto itr = vmg_.begin(); itr < vmg_.end(); itr++) {
      linearMG *pmg = static_cast<linearMG*>(*itr);
      // assume all the data are located on the same node
      // FLD *prfld = pmg->pmy_block_->prfld;
      NewtonRaphson *pnr = pmg->pmy_block_->pnr;
      pmg->LoadSource(pnr->src_, 0, NGHOST, 1.0);
      pmg->LoadFinestData(pnr->delta_u_, 0, NGHOST); // caution! should be zero
      if (mixed_implicit || !cache_coefficient_hierarchy_ || !coefficient_hierarchy_cached_
          || mode_ == 0 || pmy_mesh_->amr_updated) {
        pmg->LoadCoefficients(pnr->coeff_, NGHOST);
      } else {
        // In NRFLD the face diffusion coefficients and DCCF are fixed during a
        // hydro step.  Only the local Schur-complement diagonal changes.
        pmg->LoadCoefficient(pnr->coeff_, linearSolver::DCCS, NGHOST);
      }
      // pmg->AddFLDSource(prfld->source, NGHOST, dt_);
    }

    // std::cout << "Source loaded to linearMG. Start to solve... at " << Globals::my_rank << std::endl;

    const bool rebuild_coefficients = mixed_implicit || !cache_coefficient_hierarchy_
                                    || !coefficient_hierarchy_cached_
                                    || mode_ == 0 || pmy_mesh_->amr_updated;
    if (rebuild_coefficients) {
      SetupMultigrid(false);
      coefficient_hierarchy_cached_ = true;
    } else {
      SetupMultigrid(true);
      SetupCoefficient(linearSolver::DCCS);
      CalculateMatrixAll();
    }
    BuildGalerkinHierarchy();
    if (coefficient_diagnostics_
        && coefficient_diagnostic_count_ < coefficient_diagnostic_limit_) {
      PrintCoefficientDiagnostics();
      ++coefficient_diagnostic_count_;
    }
  }
  // std::cout << "setup done at " << Globals::my_rank << std::endl;
  const bool correction_in_meshblock = solver_->Solve(*this,stage)
      == SchurLinearSolver::CorrectionLocation::meshblock;
  // std::cout << "linearMG solve finished at " << Globals::my_rank << std::endl;

  // Return the result
  if (!correction_in_meshblock && handoff_diagnostics_
      && handoff_diagnostic_count_ < handoff_diagnostic_limit_)
    PrintHandoffDiagnostic("mg_end", true);
  if (!correction_in_meshblock) {
#pragma omp parallel for num_threads(nthreads_)
    for (auto itr = vmg_.begin(); itr < vmg_.end(); itr++) {
      linearMG *pmg = static_cast<linearMG*>(*itr);
      // FLD *prfld = pmg->pmy_block_->prfld;
      NewtonRaphson *pnr = pmg->pnr_;
      // Hydro *phydro = pmg->pmy_block_->phydro;
      pmg->RetrieveResult(pnr->delta_u_, 0, NGHOST);
      // if (pnr->output_defect)
      //   pmg->RetrieveDefect(pnr->def_, 0, NGHOST);
    }
  }

  // std::cout << "Result retrieved from linearMG at " << Globals::my_rank << std::endl;
  if (handoff_diagnostics_ && handoff_diagnostic_count_ < handoff_diagnostic_limit_)
    PrintHandoffDiagnostic("retrieved", false);
  linmgtlist_->DoTaskListOneStage(pmy_mesh_, stage);
  if (handoff_diagnostics_ && handoff_diagnostic_count_ < handoff_diagnostic_limit_)
    PrintHandoffDiagnostic("boundary", false);
  // MG and MeshRefinement use slightly different coarse/fine ghost
  // interpolation.  Polish the returned correction with the exact
  // MeshBlock boundary operator used by NRFLD, so the Newton step satisfies
  // the same discrete Jacobian that will be used to evaluate the residual.
  const int fine_sweeps = smoothing_only_
                                           ? std::max(npostsolve_smooth_,
                                                      nsmoothing_only_sweeps_)
                                           : npostsolve_smooth_;
  for (int sweep = 0; sweep < fine_sweeps; ++sweep) {
#pragma omp parallel for num_threads(nthreads_)
    for (auto itr = vmg_.begin(); itr < vmg_.end(); ++itr) {
      linearMG *pmg = static_cast<linearMG*>(*itr);
      NewtonRaphson *pnr = pmg->pnr_;
      MeshBlock *pmb = pmg->pmy_block_;
      AthenaArray<Real> &work = pmg->iteration_backup_;
      const AthenaArray<Real> &delta = pnr->delta_u_;
      const AthenaArray<Real> &coeff = pnr->coeff_;
      const AthenaArray<Real> &src = pnr->src_;
      const Real fac = dt_/SQR(pmb->pcoord->dx1f(pmb->is));
      for (int k = pmb->ks; k <= pmb->ke; ++k) {
        const int mk = k - pmb->ks + pmg->ngh_;
        for (int j = pmb->js; j <= pmb->je; ++j) {
          const int mj = j - pmb->js + pmg->ngh_;
#pragma omp simd
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            const int mi = i - pmb->is + pmg->ngh_;
            const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
            Real offdiag = (fac*coeff(linearSolver::DXMF,k,j,i)
                              + coeff(linearSolver::DXMS,k,j,i))*delta(k,j,i-1);
            offdiag += (fac*coeff(linearSolver::DXPF,k,j,i)
                              + coeff(linearSolver::DXPS,k,j,i))*delta(k,j,i+1);
            offdiag += (fac*coeff(linearSolver::DYMF,k,j,i)
                              + coeff(linearSolver::DYMS,k,j,i))*delta(k,ActiveJ(delta,j-1),i);
            offdiag += (fac*coeff(linearSolver::DYPF,k,j,i)
                              + coeff(linearSolver::DYPS,k,j,i))*delta(k,ActiveJ(delta,j+1),i);
            offdiag += (fac*coeff(linearSolver::DZMF,k,j,i)
                              + coeff(linearSolver::DZMS,k,j,i))*delta(ActiveK(delta,k-1),j,i);
            offdiag += (fac*coeff(linearSolver::DZPF,k,j,i)
                              + coeff(linearSolver::DZPS,k,j,i))*delta(ActiveK(delta,k+1),j,i);
            work(0,mk,mj,mi) = (src(k,j,i) - offdiag)/diag;
          }
        }
      }
    }
#pragma omp parallel for num_threads(nthreads_)
    for (auto itr = vmg_.begin(); itr < vmg_.end(); ++itr) {
      linearMG *pmg = static_cast<linearMG*>(*itr);
      NewtonRaphson *pnr = pmg->pnr_;
      MeshBlock *pmb = pmg->pmy_block_;
      const AthenaArray<Real> &work = pmg->iteration_backup_;
      for (int k = pmb->ks; k <= pmb->ke; ++k) {
        const int mk = k - pmb->ks + pmg->ngh_;
        for (int j = pmb->js; j <= pmb->je; ++j) {
          const int mj = j - pmb->js + pmg->ngh_;
#pragma omp simd
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            const int mi = i - pmb->is + pmg->ngh_;
            pnr->delta_u_(k,j,i) = work(0,mk,mj,mi);
          }
        }
      }
    }
    linmgtlist_->DoTaskListOneStage(pmy_mesh_, stage);
  }
  // std::cout << "linearMG boundary conditions applied." << std::endl;
  if (handoff_diagnostics_ && handoff_diagnostic_count_ < handoff_diagnostic_limit_)
    PrintHandoffDiagnostic("fine_sweeps", false);
  ++handoff_diagnostic_count_;
// #pragma omp parallel for num_threads(nthreads_)
//   for (auto itr = vmg_.begin(); itr < vmg_.end(); itr++) {
//     linearMG *pmg = static_cast<linearMG*>(*itr);
//     FLD *prfld = pmg->pmy_block_->prfld;
//     Hydro *phydro = pmg->pmy_block_->phydro;
//     // if (!prfld->only_rad)
//     //   prfld->UpdateHydroVariables(phydro->w, phydro->u, prfld->u);
//   }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void linearMG::Smooth(AthenaArray<Real> &u, const AthenaArray<Real> &src,
//!            const AthenaArray<Real> &coeff, const AthenaArray<Real> &matrix, int rlev,
//!            int il, int iu, int jl, int ju, int kl, int ku, int color, bool th)
//! \brief Implementation of the Red-Black Gauss-Seidel Smoother
//!        rlev = relative level from the finest level of this Multigrid block

void linearMG::Smooth(AthenaArray<Real> &u, const AthenaArray<Real> &src,
         const AthenaArray<Real> &coeff, const AthenaArray<Real> &matrix, int rlev,
         int il, int iu, int jl, int ju, int kl, int ku, int color, bool th) {
  color ^= pmy_driver_->coffset_;
  if (fsmoother_ == 1) { // jacobi-rb
    if (th == true && (ku-kl) >=  minth_) {
      AthenaArray<Real> &work = temp[0];
#pragma omp parallel num_threads(pmy_driver_->nthreads_)
      {
#pragma omp for
        for (int k=kl; k<=ku; k++) {
          for (int j=jl; j<=ju; j++) {
            int c = (color + k + j) & 1;
#pragma ivdep
            for (int i=il+c; i<=iu; i+=2) {
              const Real M = ApplyMatrixOffDiagonal(
                  matrix, u, k, j, i, pmy_driver_->nmatrix_);
              work(k,j,i) = (src(k,j,i) - M) / matrix(linearSolver::CCC,k,j,i);
            }
          }
        }
#pragma omp for
        for (int k=kl; k<=ku; k++) {
          for (int j=jl; j<=ju; j++) {
            int c = (color + k + j) & 1;
#pragma ivdep
            for (int i=il+c; i<=iu; i+=2) {
              u(k,j,i) += omega_ * (work(k,j,i) - u(k,j,i));
            }
          }
        }
      }
    } else {
      int t = 0;
#ifdef OPENMP_PARALLEL
      t = omp_get_thread_num();
#endif
      AthenaArray<Real> &work = temp[t];
      for (int k=kl; k<=ku; k++) {
        for (int j=jl; j<=ju; j++) {
          int c = (color + k + j) & 1;
#pragma ivdep
          for (int i=il+c; i<=iu; i+=2) {
            const Real M = ApplyMatrixOffDiagonal(
                matrix, u, k, j, i, pmy_driver_->nmatrix_);
            work(k,j,i) = (src(k,j,i) - M) / matrix(linearSolver::CCC,k,j,i);
          }
        }
      }
      for (int k=kl; k<=ku; k++) {
        for (int j=jl; j<=ju; j++) {
          int c = (color + k + j) & 1;
#pragma ivdep
          for (int i=il+c; i<=iu; i+=2) {
            u(k,j,i) += omega_ * (work(k,j,i) - u(k,j,i));
          }
        }
      }
    }
  } else { // jacobi
    if (th == true && (ku-kl) >=  minth_) {
      AthenaArray<Real> &work = temp[0];
#pragma omp parallel num_threads(pmy_driver_->nthreads_)
      {
#pragma omp for
        for (int k=kl; k<=ku; k++) {
          for (int j=jl; j<=ju; j++) {
#pragma ivdep
            for (int i=il; i<=iu; i++) {
              const Real M = ApplyMatrixOffDiagonal(
                  matrix, u, k, j, i, pmy_driver_->nmatrix_);
              work(k,j,i) = (src(k,j,i) - M) / matrix(linearSolver::CCC,k,j,i);
            }
          }
        }
#pragma omp for
        for (int k=kl; k<=ku; k++) {
          for (int j=jl; j<=ju; j++) {
#pragma ivdep
            for (int i=il; i<=iu; i++)
              u(k,j,i) += omega_ * (work(k,j,i) - u(k,j,i));
          }
        }
      }
    } else {
      int t = 0;
#ifdef OPENMP_PARALLEL
      t = omp_get_thread_num();
#endif
      AthenaArray<Real> &work = temp[t];
      for (int k=kl; k<=ku; k++) {
        for (int j=jl; j<=ju; j++) {
#pragma ivdep
          for (int i=il; i<=iu; i++) {
            const Real M = ApplyMatrixOffDiagonal(
                matrix, u, k, j, i, pmy_driver_->nmatrix_);
            work(k,j,i) = (src(k,j,i) - M) / matrix(linearSolver::CCC,k,j,i);
          }
        }
      }
      for (int k=kl; k<=ku; k++) {
        for (int j=jl; j<=ju; j++) {
#pragma ivdep
          for (int i=il; i<=iu; i++)
            u(k,j,i) += omega_ * (work(k,j,i) - u(k,j,i));
        }
      }
    }
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void linearMG::CalculateDefect(AthenaArray<Real> &def,
//!            const AthenaArray<Real> &u, const AthenaArray<Real> &src,
//!            const AthenaArray<Real> &coeff, const AthenaArray<Real> &matrix,
//!            int rlev, int il, int iu, int jl, int ju, int kl, int ku, bool th)
//! \brief Implementation of the Defect calculation
//!        rlev = relative level from the finest level of this Multigrid block

void linearMG::CalculateDefect(AthenaArray<Real> &def, const AthenaArray<Real> &u,
                    const AthenaArray<Real> &src, const AthenaArray<Real> &coeff,
                    const AthenaArray<Real> &matrix, int rlev, int il, int iu,
                    int jl, int ju, int kl, int ku, bool th) {
  // std::cout << "In linearMGFLD::CalculateDefect" << std::endl;
  Real dx;
  if (rlev <= 0) dx = rdx_*static_cast<Real>(1<<(-rlev));
  else           dx = rdx_/static_cast<Real>(1<<rlev);
  Real idx2 = 1.0/SQR(dx);

#pragma omp parallel for num_threads(pmy_driver_->nthreads_) if (th && (ku-kl) >= minth_)
  for (int k=kl; k<=ku; k++) {
    for (int j=jl; j<=ju; j++) {
#pragma omp simd
      for (int i=il; i<=iu; i++) {
        const Real M = ApplyMatrixRow(
            matrix, u, k, j, i, pmy_driver_->nmatrix_);
        // Multigrid coarse-grid correction must use the raw residual.
        // Normalizing here distorts the restricted error equation.
        def(k,j,i) = src(k,j,i) - M;
      }
    }
  }

  return;
}


//----------------------------------------------------------------------------------------
//! \fn void linearMG::CalculateFASRHS(AthenaArray<Real> &src,
//!            const AthenaArray<Real> &u, const AthenaArray<Real> &coeff,
//!            const AthenaArray<Real> &matrix, int rlev, int il, int iu, int jl, int ju,
//!            int kl, int ku, bool th)
//! \brief Implementation of the RHS calculation for FAS
//!        rlev = relative level from the finest level of this Multigrid block

void linearMG::CalculateFASRHS(AthenaArray<Real> &src, const AthenaArray<Real> &u,
                    const AthenaArray<Real> &coeff, const AthenaArray<Real> &matrix,
                    int rlev, int il, int iu, int jl, int ju, int kl, int ku, bool th) {
  // std::cout << "In linearMGFLD::CalculateFASRHS" << std::endl;
  Real dx;
  if (rlev <= 0) dx = rdx_*static_cast<Real>(1<<(-rlev));
  else           dx = rdx_/static_cast<Real>(1<<rlev);
  Real idx2 = 1.0/SQR(dx);
#pragma omp parallel for num_threads(pmy_driver_->nthreads_) if (th && (ku-kl) >= minth_)
  for (int k=kl; k<=ku; k++) {
    for (int j=jl; j<=ju; j++) {
#pragma omp simd
      for (int i=il; i<=iu; i++) {
        const Real M = ApplyMatrixRow(
            matrix, u, k, j, i, pmy_driver_->nmatrix_);
        src(k,j,i) += M;
      }
    }
  }

  return;
}

//caution, just copied from mg_gravity.cpp
//----------------------------------------------------------------------------------------
//! \fn void linearMGDriver::ProlongateOctetBoundariesFluxCons(AthenaArray<Real> &dst,
//!                           AthenaArray<Real> &cbuf, const AthenaArray<bool> &ncoarse)
//! \brief prolongate octet boundaries using the flux conservation formula

void linearMGDriver::ProlongateOctetBoundariesFluxCons(AthenaArray<Real> &dst,
                      AthenaArray<Real> &cbuf, const AthenaArray<bool> &ncoarse) {
  // std::cout << "In linearMGFLDDriver::ProlongateOctetBoundariesFluxCons" << std::endl;
  constexpr Real ot = 1.0/3.0;
  const int ngh = mgroot_->ngh_;
  const AthenaArray<Real> &u = dst;
  const int ci = ngh, cj = ngh, ck = ngh, l = ngh, r = ngh + 1;

  // x1face
  for (int ox1=-1; ox1<=1; ox1+=2) {
    if (ncoarse(1, 1, ox1+1)) {
      int i, fi, fig;
      if (ox1 > 0) i = ngh + 1, fi = ngh + 1, fig = ngh + 2;
      else         i = ngh - 1, fi = ngh,     fig = ngh - 1;
      Real ccval = cbuf(ck, cj, i);
      Real gx2c = 0.125*(cbuf(ck, cj+1, i) - cbuf(ck, cj-1, i));
      Real gx3c = 0.125*(cbuf(ck+1, cj, i) - cbuf(ck-1, cj, i));
      dst(l, l, fig) = ot*(2.0*(ccval - gx2c - gx3c) + u(l, l, fi));
      dst(l, r, fig) = ot*(2.0*(ccval + gx2c - gx3c) + u(l, r, fi));
      dst(r, l, fig) = ot*(2.0*(ccval - gx2c + gx3c) + u(r, l, fi));
      dst(r, r, fig) = ot*(2.0*(ccval + gx2c + gx3c) + u(r, r, fi));
    }
  }

  // x2face
  for (int ox2=-1; ox2<=1; ox2+=2) {
    if (ncoarse(1, ox2+1, 1)) {
      int j, fj, fjg;
      if (ox2 > 0) j = ngh + 1, fj = ngh + 1, fjg = ngh + 2;
      else         j = ngh - 1, fj = ngh,     fjg = ngh - 1;
      Real ccval = cbuf(ck, j, ci);
      Real gx1c = 0.125*(cbuf(ck, j, ci+1) - cbuf(ck, j, ci-1));
      Real gx3c = 0.125*(cbuf(ck+1, j, ci) - cbuf(ck-1, j, ci));
      dst(l, fjg, l) = ot*(2.0*(ccval - gx1c - gx3c) + u(l, fj, l));
      dst(l, fjg, r) = ot*(2.0*(ccval + gx1c - gx3c) + u(l, fj, r));
      dst(r, fjg, l) = ot*(2.0*(ccval - gx1c + gx3c) + u(r, fj, l));
      dst(r, fjg, r) = ot*(2.0*(ccval + gx1c + gx3c) + u(r, fj, r));
    }
  }

  // x3face
  for (int ox3=-1; ox3<=1; ox3+=2) {
    if (ncoarse(ox3+1, 1, 1)) {
      int k, fk, fkg;
      if (ox3 > 0) k = ngh + 1, fk = ngh + 1, fkg = ngh + 2;
      else         k = ngh - 1, fk = ngh,     fkg = ngh - 1;
      Real ccval = cbuf(k, cj, ci);
      Real gx1c = 0.125*(cbuf(k, cj, ci+1) - cbuf(k, cj, ci-1));
      Real gx2c = 0.125*(cbuf(k, cj+1, ci) - cbuf(k, cj-1, ci));
      dst(fkg, l, l) = ot*(2.0*(ccval - gx1c - gx2c) + u(fk, l, l));
      dst(fkg, l, r) = ot*(2.0*(ccval + gx1c - gx2c) + u(fk, l, r));
      dst(fkg, r, l) = ot*(2.0*(ccval - gx1c + gx2c) + u(fk, r, l));
      dst(fkg, r, r) = ot*(2.0*(ccval + gx1c + gx2c) + u(fk, r, r));
    }
  }

  return;
}




//----------------------------------------------------------------------------------------
//! \fn void linearMG::CalculateMatrix(AthenaArray<Real> &matrix, const AthenaArray<Real> &u,
//!                 const AthenaArray<Real> &src, const AthenaArray<Real> &coeff,
//!                 int rlev, int il, int iu, int jl, int ju, int kl, int ku, bool th)
//! \brief calculate Matrix element for FLD
//!        rlev = relative level from the finest level of this Multigrid block

void linearMG::CalculateMatrix(AthenaArray<Real> &matrix, const AthenaArray<Real> &u,
                     const AthenaArray<Real> &src, const AthenaArray<Real> &coeff,
                     int rlev, int il, int iu, int jl, int ju, int kl, int ku, bool th) {
  Real dx, dt = pmy_driver_->dt_;
  if (rlev <= 0) dx = rdx_*static_cast<Real>(1<<(-rlev));
  else           dx = rdx_/static_cast<Real>(1<<rlev);
  Real fac = dt/SQR(dx);
#pragma omp parallel for num_threads(pmy_driver_->nthreads_) if (th && (ku-kl) >= minth_)
  for (int k=kl; k<=ku; k++) {
    for (int j=jl; j<=ju; j++) {
#pragma omp simd
      for (int i=il; i<=iu; i++) {
        for (int n = linearSolver::NMATRIX; n < pmy_driver_->nmatrix_; ++n)
          matrix(n,k,j,i) = 0.0;
        // center
        matrix(linearSolver::CCC,k,j,i) = fac*coeff(linearSolver::DCCF,k,j,i)
                                            + coeff(linearSolver::DCCS,k,j,i);
        // face
        matrix(linearSolver::CCM,k,j,i) = fac*coeff(linearSolver::DXMF,k,j,i)
                                            + coeff(linearSolver::DXMS,k,j,i);
        matrix(linearSolver::CCP,k,j,i) = fac*coeff(linearSolver::DXPF,k,j,i)
                                            + coeff(linearSolver::DXPS,k,j,i);
        matrix(linearSolver::CMC,k,j,i) = fac*coeff(linearSolver::DYMF,k,j,i)
                                            + coeff(linearSolver::DYMS,k,j,i);
        matrix(linearSolver::CPC,k,j,i) = fac*coeff(linearSolver::DYPF,k,j,i)
                                            + coeff(linearSolver::DYPS,k,j,i);
        matrix(linearSolver::MCC,k,j,i) = fac*coeff(linearSolver::DZMF,k,j,i)
                                            + coeff(linearSolver::DZMS,k,j,i);
        matrix(linearSolver::PCC,k,j,i) = fac*coeff(linearSolver::DZPF,k,j,i)
                                            + coeff(linearSolver::DZPS,k,j,i);
      }
    }
  }
  return;
}
