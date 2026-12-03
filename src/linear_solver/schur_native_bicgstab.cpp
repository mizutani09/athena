// Built-in fixed-preconditioner Krylov method for NR-FLD Schur systems.
// The matrix-free operator, MPI vector operations, and boundary exchange are
// supplied by SchurLinearSystem; Lis is not required.
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include "../athena.hpp"
#include "../globals.hpp"
#include "linearMG/linearMG.hpp"
#include "schur_linear_system.hpp"
#include "schur_native_bicgstab.hpp"

SchurLinearSolver::CorrectionLocation NativeBiCGSTABSchurLinearSolver::Solve(
    linearMGDriver &driver, int stage) {
  SchurLinearSystem system(driver,stage,driver.fgmres_compact_basis_);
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
  while (true_relative_residual > driver.fgmres_threshold_
         && iterations < driver.fgmres_max_iterations_) {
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
    system.ApplyPreconditioner(*Preconditioner(),p,phat,preconditioner_calls);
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
    if (snorm/bnorm <= driver.fgmres_threshold_) {
      ops.Axpy(x,static_cast<Real>(alpha),phat);
    } else {
      system.ApplyPreconditioner(*Preconditioner(),s,shat,preconditioner_calls);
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
    if (snorm/bnorm <= driver.fgmres_threshold_
        || recursive_relative <= driver.fgmres_threshold_) {
      system.Apply(x,ax);
      ops.Copy(s,b);
      ops.Axpy(s,-1.0,ax);
      true_relative_residual = static_cast<Real>(ops.Norm(s)/bnorm);
      if (true_relative_residual > driver.fgmres_threshold_) {
        failure = "recursive_true_residual_gap";
        break;
      }
      break;
    }
    rho_old = rho;
  }
  if (bnorm != 0.0L && iterations >= driver.fgmres_max_iterations_
      && true_relative_residual > driver.fgmres_threshold_ && failure.empty())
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
              << " target=" << driver.fgmres_threshold_
              << " preconditioner=" << Preconditioner()->Name()
              << " preconditioner_calls=" << preconditioner_calls
              << " reduction_calls=" << ops.ReductionCalls()
              << " failure=" << (failure.empty() ? "none" : failure)
              << std::endl;
  if (!failure.empty() || !std::isfinite(true_relative_residual)
      || true_relative_residual > driver.fgmres_threshold_) {
    std::stringstream msg;
    msg << "### FATAL ERROR in NativeBiCGSTABSchurLinearSolver::Solve\n"
        << "BiCGSTAB failed: " << failure << ", true relative residual="
        << true_relative_residual << ", iterations=" << iterations << ".\n";
    ATHENA_ERROR(msg);
  }
  return CorrectionLocation::meshblock;
}

