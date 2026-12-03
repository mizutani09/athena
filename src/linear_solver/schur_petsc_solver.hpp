#ifndef LINEAR_SOLVER_SCHUR_PETSC_SOLVER_HPP_
#define LINEAR_SOLVER_SCHUR_PETSC_SOLVER_HPP_

#ifdef NRFLD_PETSC
#include <memory>
#include <string>
#include <utility>

#include "schur_linear_solver.hpp"

// Optional PETSc KSP adapter. The Schur contract owns the operator and
// preconditioner; PETSc sees only its local owned-cell packing.
class PetscSchurLinearSolver final : public SchurLinearSolver {
 public:
  PetscSchurLinearSolver(std::string method,
                         std::unique_ptr<SchurPreconditioner> pc)
      : SchurLinearSolver(std::move(pc)), method_(std::move(method)) {}
  CorrectionLocation Solve(SchurLinearSystem &system) final;

 private:
  std::string method_;
};
#endif

#endif  // LINEAR_SOLVER_SCHUR_PETSC_SOLVER_HPP_
