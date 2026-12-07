#include "schur_solver_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../parameter_input.hpp"
#include "schur_lis_adapter.hpp"
#include "schur_preconditioner.hpp"

namespace {
[[noreturn]] void SchurConfigurationError(const std::string &message) {
  // Athena++'s constructor exception handler can return process status 0.
  // Make Schur configuration failures visible to MPI launchers and CI.
  std::cerr << message << std::endl;
  std::exit(EXIT_FAILURE);
}

}

Real ReadSchurRealOption(ParameterInput *pin, const char *name,
                         const char *legacy, Real fallback) {
  const bool modern_set = pin->DoesParameterExist("nrfld", name) != 0;
  const bool legacy_set = pin->DoesParameterExist("nrfld", legacy) != 0;
  if (!modern_set) return pin->GetOrAddReal("nrfld", legacy, fallback);
  const Real modern = pin->GetReal("nrfld", name);
  if (legacy_set && pin->GetReal("nrfld", legacy) != modern)
    SchurConfigurationError(std::string("conflicting nrfld/") + name
                            + " and nrfld/" + legacy);
  return modern;
}

int ReadSchurIntegerOption(ParameterInput *pin, const char *name,
                           const char *legacy, int fallback) {
  const bool modern_set = pin->DoesParameterExist("nrfld", name) != 0;
  const bool legacy_set = pin->DoesParameterExist("nrfld", legacy) != 0;
  if (!modern_set) return pin->GetOrAddInteger("nrfld", legacy, fallback);
  const int modern = pin->GetInteger("nrfld", name);
  if (legacy_set && pin->GetInteger("nrfld", legacy) != modern)
    SchurConfigurationError(std::string("conflicting nrfld/") + name
                            + " and nrfld/" + legacy);
  return modern;
}

bool ReadSchurBooleanOption(ParameterInput *pin, const char *name,
                            const char *legacy, bool fallback) {
  const bool modern_set = pin->DoesParameterExist("nrfld", name) != 0;
  const bool legacy_set = pin->DoesParameterExist("nrfld", legacy) != 0;
  if (!modern_set) return pin->GetOrAddBoolean("nrfld", legacy, fallback);
  const bool modern = pin->GetBoolean("nrfld", name);
  if (legacy_set && pin->GetBoolean("nrfld", legacy) != modern)
    SchurConfigurationError(std::string("conflicting nrfld/") + name
                            + " and nrfld/" + legacy);
  return modern;
}

SchurSolverOptions ReadSchurSolverOptions(ParameterInput *pin) {
  SchurSolverOptions opts{};
  opts.tolerance = ReadSchurRealOption(
      pin, "linear_tolerance", "fgmres_threshold", 1.0e-8);
  opts.roundoff_cap = pin->GetOrAddReal("nrfld", "fgmres_roundoff_cap", 0.0);
  opts.precision_floor_factor = pin->GetOrAddReal(
      "nrfld", "fgmres_precision_floor_factor", 0.0);
  opts.restart = pin->GetOrAddInteger("nrfld", "fgmres_restart", 20);
  opts.max_iterations = ReadSchurIntegerOption(
      pin, "linear_max_iterations", "fgmres_max_iterations", 200);
  opts.mg_vcycles = pin->GetOrAddInteger("nrfld", "fgmres_mg_vcycles", 1);
  opts.uniform_pcg_threshold = pin->GetOrAddReal(
      "nrfld", "uniform_pcg_threshold", 1.0e-10);
  opts.uniform_pcg_max_iterations = pin->GetOrAddInteger(
      "nrfld", "uniform_pcg_max_iterations", 10000);
  opts.linearity_check = pin->GetOrAddBoolean(
      "nrfld", "fgmres_linearity_check", false);
  opts.linearity_check_each_solve = pin->GetOrAddBoolean(
      "nrfld", "fgmres_linearity_check_each_solve", false);
  opts.backward_error_diagnostics = pin->GetOrAddBoolean(
      "nrfld", "fgmres_backward_error_diagnostics", false);
  opts.compact_basis = pin->GetOrAddBoolean(
      "nrfld", "fgmres_compact_basis", true);
  opts.reuse_basis = pin->GetOrAddBoolean(
      "nrfld", "fgmres_reuse_basis", true);
  opts.batched_reductions = pin->GetOrAddBoolean(
      "nrfld", "fgmres_batched_reductions", true);
  if (!std::isfinite(opts.precision_floor_factor)
      || opts.precision_floor_factor < 0.0)
    SchurConfigurationError(
        "nrfld/fgmres_precision_floor_factor must be finite and nonnegative.");
  if (!(opts.tolerance > 0.0) || !std::isfinite(opts.tolerance)
      || !std::isfinite(opts.roundoff_cap) || opts.roundoff_cap < 0.0
      || (opts.roundoff_cap > 0.0
          && (opts.roundoff_cap < opts.tolerance
              || opts.roundoff_cap > 10.0*opts.tolerance))
      || opts.restart <= 0 || opts.max_iterations <= 0
      || opts.mg_vcycles <= 0)
    SchurConfigurationError(
        "Krylov thresholds must be finite and positive, and iteration, "
        "restart, and MG V-cycle counts must be positive. The opt-in "
        "roundoff cap must lie in [target, 10*target].");
  return opts;
}

SchurSolverSelection SelectSchurSolver(ParameterInput *pin, bool low_dimension,
                                       bool multilevel, bool fas,
                                       bool residual_minimizing_prolongation) {
  SchurSolverSelection cfg;
  const bool legacy_uniform_pcg = pin->GetOrAddBoolean("nrfld", "uniform_pcg", false);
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
    msg << "### FATAL ERROR in SelectSchurSolver" << std::endl
        << "nrfld/uniform_pcg=true conflicts with nrfld/linear_solver="
        << linear_solver << "." << std::endl;
    SchurConfigurationError(msg.str());
  }
  if (legacy_uniform_pcg) linear_solver = "uniform_pcg";
  const bool has_common_preconditioner =
      pin->DoesParameterExist("nrfld", "linear_preconditioner") != 0;
  const std::string common_preconditioner = has_common_preconditioner
      ? pin->GetString("nrfld", "linear_preconditioner") : "";
  std::unique_ptr<SchurPreconditioner> preconditioner;
  if (linear_solver == "fgmres" || linear_solver == "portable_fgmres"
      || linear_solver == "bicgstab") {
    const std::string native_preconditioner = has_common_preconditioner
        ? common_preconditioner
        : ((linear_solver == "fgmres" || linear_solver == "portable_fgmres")
           && !low_dimension ? "mg_vcycle" : "jacobi");
    try {
      preconditioner = MakeSchurPreconditioner(native_preconditioner);
    } catch (const std::invalid_argument &e) {
      throw std::runtime_error(e.what());
    }
    if (!preconditioner->SupportsMatrixFreeKrylov()) {
      throw std::runtime_error(
          "nrfld/linear_preconditioner is unavailable for native Krylov.");
    }
    if (linear_solver == "bicgstab" && !preconditioner->IsFixedLinear())
      throw std::runtime_error(
          "native BiCGSTAB requires a fixed linear preconditioner.");
  }
  if (linear_solver == "lis_user") {
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
    const bool has_legacy_lis_preconditioner =
        pin->DoesParameterExist("nrfld", "lis_preconditioner") != 0;
    cfg.lis_options.matrix_format = pin->GetOrAddString("nrfld", "lis_matrix_format", "user");
    cfg.lis_options.method = pin->GetOrAddString("nrfld", "lis_method", "fgmres");
    cfg.lis_options.preconditioner = pin->GetOrAddString("nrfld", "lis_preconditioner", "mg_vcycle");
    if (has_common_preconditioner && has_legacy_lis_preconditioner
        && common_preconditioner != cfg.lis_options.preconditioner)
      SchurConfigurationError("nrfld/linear_preconditioner conflicts with "
                            "nrfld/lis_preconditioner.");
    if (has_common_preconditioner) cfg.lis_options.preconditioner = common_preconditioner;
    try {
      preconditioner = MakeSchurLisPreconditioner(cfg.lis_options.preconditioner);
    } catch (const std::invalid_argument &e) {
      SchurConfigurationError(e.what());
    }
    cfg.lis_options.allow_static_amr = pin->GetOrAddBoolean(
        "nrfld", "lis_allow_static_amr", false);
    cfg.lis_options.allow_adaptive_amr = pin->GetOrAddBoolean(
        "nrfld", "lis_allow_adaptive_amr", false);
    cfg.lis_options.allow_fixed_mg_bicgstab = pin->GetOrAddBoolean(
        "nrfld", "lis_allow_fixed_mg_bicgstab", false);
    cfg.lis_options.allow_fixed_mg_gmres = pin->GetOrAddBoolean(
        "nrfld", "lis_allow_fixed_mg_gmres", false);
    const std::vector<std::string> lis_methods = {
        "gmres", "fgmres", "bicgstab", "cgs", "bicgstabl", "gpbicg",
        "tfqmr", "bicgsafe", "idr1", "idrs", "orthomin"};
    if (std::find(lis_methods.begin(), lis_methods.end(), cfg.lis_options.method)
            == lis_methods.end()
        || (cfg.lis_options.matrix_format != "user" && cfg.lis_options.matrix_format != "csr")
        || !SchurLisSupportsPreconditioner(preconditioner->Name(),cfg.lis_options.matrix_format)) {
      std::stringstream msg;
      msg << "nrfld/lis_method must be one of gmres, fgmres, bicgstab, cgs, "
          << "bicgstabl, gpbicg, tfqmr, bicgsafe, idr1, idrs, orthomin; "
          << "lis_matrix_format=user permits none/jacobi/mg_vcycle; "
          << "lis_matrix_format=csr permits "
          << "none/jacobi/ilu/ilut/iluc/ssor/saamg.";
      SchurConfigurationError(msg.str());
    }
#ifndef USE_SAAMG
    if (cfg.lis_options.preconditioner == "saamg") SchurConfigurationError(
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
        ((cfg.lis_options.method == "bicgstab" && cfg.lis_options.allow_fixed_mg_bicgstab)
         || (cfg.lis_options.method == "gmres" && cfg.lis_options.allow_fixed_mg_gmres))
        && !fas
        && !residual_minimizing_prolongation
        && (!multilevel
            || (correction_prolongation == "constant"
                && coarse_solver == "legacy"));
    if (preconditioner->RequiresMultigrid() && cfg.lis_options.method != "fgmres"
        && !fixed_mg_krylov) {
      std::stringstream msg;
      msg << "Lis mg_vcycle requires fgmres, or bicgstab/gmres with the "
          << "matching lis_allow_fixed_mg_* flag=true, fas=false, "
          << "residual_minimizing_prolongation=false, and constant "
          << "AMR correction prolongation and coarse_solver=legacy "
          << "on multilevel meshes.";
      SchurConfigurationError(msg.str());
    }
#else
    std::stringstream msg;
    msg << "nrfld/linear_solver=lis_user requires an opt-in NRFLD_LIS_SERIAL "
        << "or NRFLD_LIS_MPI build.";
    SchurConfigurationError(msg.str());
#endif
  } else if (linear_solver == "petsc") {
#ifdef NRFLD_PETSC
    cfg.petsc_method = pin->GetOrAddString("nrfld", "petsc_method", "fgmres");
    if (cfg.petsc_method != "fgmres" && cfg.petsc_method != "gmres"
        && cfg.petsc_method != "bcgs")
      SchurConfigurationError("nrfld/petsc_method must be fgmres, gmres, or bcgs.");
    const std::string pc_name = has_common_preconditioner
        ? common_preconditioner : (low_dimension ? "jacobi" : "mg_vcycle");
    try {
      preconditioner = MakeSchurPreconditioner(pc_name);
    } catch (const std::invalid_argument &e) {
      SchurConfigurationError(e.what());
    }
    if (cfg.petsc_method != "fgmres" && !preconditioner->IsFixedLinear())
      SchurConfigurationError(
          "PETSc GMRES/BCGS requires a fixed linear preconditioner; use fgmres with MG.");
#else
    SchurConfigurationError(
        "nrfld/linear_solver=petsc requires an opt-in NRFLD_PETSC build.");
#endif
  } else if (linear_solver != "mg" && linear_solver != "fgmres"
             && linear_solver != "portable_fgmres"
             && linear_solver != "bicgstab"
             && linear_solver != "uniform_pcg") {
    std::stringstream msg;
    msg << "### FATAL ERROR in SelectSchurSolver" << std::endl
        << "nrfld/linear_solver must be mg, fgmres, portable_fgmres, "
           "bicgstab, uniform_pcg, "
           "lis_user, or petsc." << std::endl;
    SchurConfigurationError(msg.str());
  }
  if (has_common_preconditioner && linear_solver != "fgmres"
      && linear_solver != "portable_fgmres"
      && linear_solver != "bicgstab"
      && linear_solver != "lis_user"
      && linear_solver != "petsc") {
    throw std::runtime_error(
        "nrfld/linear_preconditioner applies to a Krylov solver only.");
  }
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
  if (linear_solver == "lis_user")
    cfg.solver = MakeLisSchurLinearSolver(
        std::move(preconditioner),std::move(cfg.lis_options));
  else
#endif
    cfg.solver = MakeSchurLinearSolver(
        linear_solver,std::move(preconditioner),cfg.petsc_method);
  cfg.name = linear_solver;
  return cfg;
}
