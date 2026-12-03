#ifndef LINEAR_SOLVER_SCHUR_LINEAR_SYSTEM_HPP_
#define LINEAR_SOLVER_SCHUR_LINEAR_SYSTEM_HPP_

#include "schur_vector_ops.hpp"

class linearMGDriver;
class MeshBlock;

// One prepared NR-FLD Newton-Schur system. Solvers and optional library
// adapters use this narrow facade rather than reaching into MeshBlock data.
// The driver still owns coefficients, boundary exchange, and MG storage.
class SchurLinearSystem {
 public:
  SchurLinearSystem(linearMGDriver &driver, int stage, bool compact);

  SchurVectorOps &Vectors() { return vectors_; }
  const SchurVectorOps &Vectors() const { return vectors_; }
  void ReadRhs(SchurBlockVector &rhs) const;
  void Apply(const SchurBlockVector &x, SchurBlockVector &out) const;
  void ApplyPreconditioner(const SchurPreconditioner &pc,
                           const SchurBlockVector &rhs,
                           SchurBlockVector &out, int &calls) const;
  void StoreCorrection(const SchurBlockVector &x) const;

 private:
  static std::vector<MeshBlock *> OwnedBlocks(linearMGDriver &driver);
  linearMGDriver &driver_;
  int stage_;
  SchurVectorOps vectors_;
};

#endif  // LINEAR_SOLVER_SCHUR_LINEAR_SYSTEM_HPP_
