#ifndef LINEAR_SOLVER_SCHUR_VECTOR_OPS_HPP_
#define LINEAR_SOLVER_SCHUR_VECTOR_OPS_HPP_

#include <cstddef>
#include <utility>
#include <vector>

#include "schur_preconditioner.hpp"

class MeshBlock;

// Owned cells are the vector space. Ghost cells belong to the operator and
// are exchanged only when a matvec loads a direction into the MeshBlocks.
// This layout is shared by the native Krylov solver and its preconditioners.
class SchurVectorOps {
 public:
  SchurVectorOps(std::vector<MeshBlock *> blocks, bool compact)
      : blocks_(std::move(blocks)), compact_(compact) {}

  SchurBlockVector Make() const;
  Real &At(SchurBlockVector &x, std::size_t block, int k, int j, int i) const;
  Real At(const SchurBlockVector &x, std::size_t block, int k, int j, int i) const;
  void Copy(SchurBlockVector &dst, const SchurBlockVector &src) const;
  void Scale(SchurBlockVector &x, Real factor) const;
  void Axpy(SchurBlockVector &y, Real factor, const SchurBlockVector &x) const;
  long double LocalDot(const SchurBlockVector &x, const SchurBlockVector &y) const;
  void Reduce(long double &value);
  void ReduceMany(std::vector<long double> &values);
  long double Dot(const SchurBlockVector &x, const SchurBlockVector &y);
  long double Norm(const SchurBlockVector &x);
  long long ReductionCalls() const { return reduction_calls_; }

 private:
  std::vector<MeshBlock *> blocks_;
  bool compact_;
  long long reduction_calls_{0};
};

#endif  // LINEAR_SOLVER_SCHUR_VECTOR_OPS_HPP_
