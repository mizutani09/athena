#ifndef LINEAR_SOLVER_SCHUR_PORTABLE_FGMRES_HPP_
#define LINEAR_SOLVER_SCHUR_PORTABLE_FGMRES_HPP_

#include "schur_linear_solver.hpp"

class PortableFGMRESSchurLinearSolver final : public SchurLinearSolver {
 public:
  explicit PortableFGMRESSchurLinearSolver(
      std::unique_ptr<SchurPreconditioner> preconditioner)
      : SchurLinearSolver(std::move(preconditioner)) {}
  void Solve(SchurLinearSystem &system) final;
};

#endif  // LINEAR_SOLVER_SCHUR_PORTABLE_FGMRES_HPP_
