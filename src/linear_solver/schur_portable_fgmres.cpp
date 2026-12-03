#include <iostream>
#include <stdexcept>

#include "../globals.hpp"
#include "krylov.hpp"
#include "schur_linear_system.hpp"
#include "schur_portable_fgmres.hpp"

namespace {
using Vector = SchurBlockVector;

class AthenaVectors final : public krylov::VectorOps<Vector> {
 public:
  explicit AthenaVectors(SchurVectorOps &ops) : ops_(ops) {}
  Vector Create() const final { return ops_.Make(); }
  void Copy(Vector &dst, const Vector &src) const final { ops_.Copy(dst,src); }
  void Scale(Vector &x, double a) const final { ops_.Scale(x,a); }
  void Axpy(Vector &y, double a, const Vector &x) const final { ops_.Axpy(y,a,x); }
  double Dot(const Vector &x, const Vector &y) const final {
    return static_cast<double>(ops_.Dot(x,y));
  }
 private:
  SchurVectorOps &ops_;
};

class AthenaOperator final : public krylov::LinearOperator<Vector> {
 public:
  explicit AthenaOperator(SchurLinearSystem &system) : system_(system) {}
  void Apply(const Vector &x, Vector &out) const final { system_.Apply(x,out); }
 private:
  SchurLinearSystem &system_;
};

class AthenaPreconditioner final : public krylov::Preconditioner<Vector> {
 public:
  AthenaPreconditioner(SchurLinearSystem &system, const SchurPreconditioner &pc,
                      int &calls) : system_(system), pc_(pc), calls_(calls) {}
  void Apply(const Vector &rhs, Vector &out) const final {
    system_.ApplyPreconditioner(pc_,rhs,out,calls_);
  }
 private:
  SchurLinearSystem &system_;
  const SchurPreconditioner &pc_;
  int &calls_;
};
}

void PortableFGMRESSchurLinearSolver::Solve(SchurLinearSystem &system) {
  AthenaVectors vectors(system.Vectors());
  AthenaOperator op(system);
  int preconditioner_calls = 0;
  AthenaPreconditioner pc(system,*Preconditioner(),preconditioner_calls);
  Vector rhs = vectors.Create(), correction = vectors.Create();
  system.ReadRhs(rhs);
  krylov::Options options;
  options.restart = system.Options().restart;
  options.max_iterations = system.Options().max_iterations;
  options.relative_tolerance = system.Options().tolerance;
  const auto result = krylov::FGMRES(op,pc,vectors,rhs,correction,options);
  if (Globals::my_rank == 0)
    std::cout << "[LINEAR_PORTABLE_FGMRES] iterations=" << result.iterations
              << " preconditioner_calls=" << preconditioner_calls
              << " true_relative_residual=" << result.true_relative_residual
              << " status=" << static_cast<int>(result.status) << std::endl;
  if (result.status != krylov::Result::Status::converged)
    throw std::runtime_error("portable FGMRES failed to converge");
  system.StoreCorrection(correction);
}
