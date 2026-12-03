#ifndef LINEAR_SOLVER_SCHUR_NATIVE_BICGSTAB_HPP_
#define LINEAR_SOLVER_SCHUR_NATIVE_BICGSTAB_HPP_

#include <memory>
#include <utility>

#include "schur_linear_solver.hpp"

// Fixed-preconditioner BiCGSTAB on the NR-FLD matrix-free Schur operator.
class NativeBiCGSTABSchurLinearSolver final : public SchurLinearSolver {
 public:
  explicit NativeBiCGSTABSchurLinearSolver(std::unique_ptr<SchurPreconditioner> pc)
      : SchurLinearSolver(std::move(pc)) {}
  CorrectionLocation Solve(linearMGDriver &driver, int stage) final;
};

#endif  // LINEAR_SOLVER_SCHUR_NATIVE_BICGSTAB_HPP_
