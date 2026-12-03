#ifndef LINEAR_SOLVER_SCHUR_LINEAR_SYSTEM_HPP_
#define LINEAR_SOLVER_SCHUR_LINEAR_SYSTEM_HPP_

#include "schur_vector_ops.hpp"

class MeshBlock;

// Solver settings are copied from the physical driver when a system is prepared.
// They are independent of the multigrid implementation and preserve legacy defaults.
struct SchurSolverOptions {
  Real tolerance, roundoff_cap, precision_floor_factor;
  int restart, max_iterations, mg_vcycles;
  bool linearity_check, linearity_check_each_solve;
  bool backward_error_diagnostics, compact_basis, reuse_basis, batched_reductions;
};

// The solver sees only a prepared Schur problem. This contract has no MG driver
// type and can be implemented by another operator without changing Krylov code.
class SchurLinearSystem {
 public:
  virtual ~SchurLinearSystem() = default;
  virtual SchurVectorOps &Vectors() = 0;
  virtual const SchurSolverOptions &Options() const = 0;
  virtual const std::vector<MeshBlock *> &Blocks() const = 0;
  virtual const AthenaArray<Real> &Coefficients(std::size_t block) const = 0;
  virtual const AthenaArray<Real> &Correction(std::size_t block) const = 0;
  virtual Real TimeStep() const = 0;
  virtual int Cycle() const = 0;
  virtual bool Multilevel() const = 0;
  virtual void ReadRhs(SchurBlockVector &rhs) const = 0;
  virtual void Apply(const SchurBlockVector &x, SchurBlockVector &out) const = 0;
  void ApplyPreconditioner(const SchurPreconditioner &pc,
                           const SchurBlockVector &rhs,
                           SchurBlockVector &out, int &calls) const;
  virtual void StoreCorrection(const SchurBlockVector &x) const = 0;
  virtual void ApplyBackendPreconditioner(const SchurPreconditioner &pc,
                                          const SchurBlockVector &rhs,
                                          SchurBlockVector &out,
                                          int &calls) const = 0;
};

#endif  // LINEAR_SOLVER_SCHUR_LINEAR_SYSTEM_HPP_
