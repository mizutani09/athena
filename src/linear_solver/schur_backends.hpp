#ifndef LINEAR_SOLVER_SCHUR_BACKENDS_HPP_
#define LINEAR_SOLVER_SCHUR_BACKENDS_HPP_

// Specialized physical algorithms expose separate capabilities. Krylov solvers
// use only SchurLinearSystem and never depend on these implementations.
#include "schur_preconditioner.hpp"

struct SchurLisOptions;
class SchurMGOperations {
 public:
  virtual ~SchurMGOperations() = default;
  virtual void ApplyVcycle(const SchurBlockVector &rhs,
                           SchurBlockVector &out, int &calls) = 0;
  virtual void SolveDirect(bool replace_solve_with_jacobi) = 0;
};

class SchurDirectMGBackend {
 public:
  virtual ~SchurDirectMGBackend() = default;
  virtual void SolveDirectMG() const = 0;
};

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
class SchurLisBackend {
 public:
  virtual ~SchurLisBackend() = default;
  virtual void SolveLis(const SchurLisOptions &options) const = 0;
};
#endif

#endif  // LINEAR_SOLVER_SCHUR_BACKENDS_HPP_
