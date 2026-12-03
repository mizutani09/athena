#include <stdexcept>
#include <utility>

#include "schur_linear_system.hpp"
#include "schur_preconditioner.hpp"

void SchurPreconditioner::ApplyNative(const SchurLinearSystem &,
                                     const SchurBlockVector &,
                                     SchurBlockVector &, int &) const {
  throw std::logic_error("preconditioner has no native FGMRES application: " + Name());
}

class IdentitySchurPreconditioner final : public SchurPreconditioner {
 public:
  IdentitySchurPreconditioner() : SchurPreconditioner("none") {}
  bool SupportsNativeKrylov() const final { return true; }
  bool IsFixedLinear() const final { return true; }
  void ApplyNative(const SchurLinearSystem &, const SchurBlockVector &rhs,
                   SchurBlockVector &out, int &calls) const final {
    for (std::size_t block = 0; block < rhs.size(); ++block) out[block] = rhs[block];
    ++calls;
  }
};

class JacobiSchurPreconditioner final : public SchurPreconditioner {
 public:
  JacobiSchurPreconditioner() : SchurPreconditioner("jacobi") {}
  bool SupportsNativeKrylov() const final { return true; }
  bool IsFixedLinear() const final { return true; }
  void ApplyNative(const SchurLinearSystem &system, const SchurBlockVector &rhs,
                   SchurBlockVector &out, int &calls) const final {
    system.ApplyBackendPreconditioner(*this,rhs,out,calls);
  }
};

class MGSchurPreconditioner final : public SchurPreconditioner {
 public:
  MGSchurPreconditioner() : SchurPreconditioner("mg_vcycle") {}
  bool SupportsNativeKrylov() const final { return true; }
  bool RequiresMultigrid() const final { return true; }
  void ApplyNative(const SchurLinearSystem &system, const SchurBlockVector &rhs,
                   SchurBlockVector &out, int &calls) const final {
    system.ApplyBackendPreconditioner(*this,rhs,out,calls);
  }
};

std::unique_ptr<SchurPreconditioner> MakeSchurPreconditioner(const std::string &name) {
  if (name == "none")
    return std::unique_ptr<SchurPreconditioner>(new IdentitySchurPreconditioner);
  if (name == "jacobi")
    return std::unique_ptr<SchurPreconditioner>(new JacobiSchurPreconditioner);
  if (name == "mg_vcycle")
    return std::unique_ptr<SchurPreconditioner>(new MGSchurPreconditioner);
  throw std::invalid_argument("unsupported NR-FLD Schur preconditioner: " + name);
}
