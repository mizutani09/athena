#ifndef LINEAR_SOLVER_SCHUR_UNIFORM_PCG_HPP_
#define LINEAR_SOLVER_SCHUR_UNIFORM_PCG_HPP_

#include "schur_linear_solver.hpp"

// Reference solver for one uniform, uncoupled MeshBlock. This intentionally
// retains its original stencil and stopping rule as a diagnostic baseline.
class UniformPCGSchurLinearSolver final : public SchurLinearSolver {
 public:
  UniformPCGSchurLinearSolver() : SchurLinearSolver(nullptr) {}
  CorrectionLocation Solve(SchurLinearSystem &system) final;
};

#endif  // LINEAR_SOLVER_SCHUR_UNIFORM_PCG_HPP_
