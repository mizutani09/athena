#ifndef LINEAR_SOLVER_SCHUR_ATHENA_SYSTEM_HPP_
#define LINEAR_SOLVER_SCHUR_ATHENA_SYSTEM_HPP_

#include "schur_linear_system.hpp"
#include "schur_backends.hpp"

class linearMGDriver;

// Athena++ NR-FLD adapter. The MG driver is a detail of this implementation.
class AthenaSchurLinearSystem final : public SchurLinearSystem,
                                      public SchurDirectMGBackend,
                                      public SchurReferencePCGBackend
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
                                      , public SchurLisBackend
#endif
                                      {
 public:
  AthenaSchurLinearSystem(linearMGDriver &driver, int stage, bool compact);
  SchurVectorOps &Vectors() final { return vectors_; }
  const SchurSolverOptions &Options() const final { return options_; }
  const std::vector<MeshBlock *> &Blocks() const final { return blocks_; }
  const AthenaArray<Real> &Coefficients(std::size_t block) const final;
  const AthenaArray<Real> &Correction(std::size_t block) const final;
  Real TimeStep() const final;
  int Cycle() const final;
  bool Multilevel() const final;
  void ReadRhs(SchurBlockVector &rhs) const final;
  void Apply(const SchurBlockVector &x, SchurBlockVector &out) const final;
  void StoreCorrection(const SchurBlockVector &x) const final;
  void ApplyBackendPreconditioner(const SchurPreconditioner &pc,
                                  const SchurBlockVector &rhs,
                                  SchurBlockVector &out,
                                  int &calls) const final;
  void SolveDirectMG() const final;
  void SolveUniformPCG() const final;
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
  void SolveLis() const final;
#endif

 private:
  static std::vector<MeshBlock *> OwnedBlocks(linearMGDriver &driver);
  linearMGDriver &driver_;
  int stage_;
  std::vector<MeshBlock *> blocks_;
  SchurSolverOptions options_;
  SchurVectorOps vectors_;
};

#endif  // LINEAR_SOLVER_SCHUR_ATHENA_SYSTEM_HPP_
