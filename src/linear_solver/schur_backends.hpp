#ifndef LINEAR_SOLVER_SCHUR_BACKENDS_HPP_
#define LINEAR_SOLVER_SCHUR_BACKENDS_HPP_

// Specialized physical algorithms expose separate capabilities. Krylov solvers
// use only SchurLinearSystem and never depend on these implementations.
class SchurDirectMGBackend {
 public:
  virtual ~SchurDirectMGBackend() = default;
  virtual void SolveDirectMG() const = 0;
};

class SchurReferencePCGBackend {
 public:
  virtual ~SchurReferencePCGBackend() = default;
  virtual void SolveUniformPCG() const = 0;
};

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
class SchurLisBackend {
 public:
  virtual ~SchurLisBackend() = default;
  virtual void SolveLis() const = 0;
};
#endif

#endif  // LINEAR_SOLVER_SCHUR_BACKENDS_HPP_
