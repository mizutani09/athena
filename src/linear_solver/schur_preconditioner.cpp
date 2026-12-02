#include <stdexcept>
#include <utility>

#include "linearMG/linearMG.hpp"
#include "schur_preconditioner.hpp"

void SchurPreconditioner::ApplyNative(linearMGDriver &,
                                     const SchurBlockVector &,
                                     SchurBlockVector &, int &) const {
  throw std::logic_error("preconditioner has no native FGMRES application: " + Name());
}

class IdentitySchurPreconditioner final : public SchurPreconditioner {
 public:
  IdentitySchurPreconditioner() : SchurPreconditioner("none") {}
  bool SupportsNativeFGMRES() const final { return true; }
  bool SupportsLisFormat(const std::string &format) const final {
    return format == "user" || format == "csr";
  }
  void ApplyNative(linearMGDriver &, const SchurBlockVector &rhs,
                   SchurBlockVector &out, int &calls) const final {
    for (std::size_t block = 0; block < rhs.size(); ++block) out[block] = rhs[block];
    ++calls;
  }
};

class JacobiSchurPreconditioner final : public SchurPreconditioner {
 public:
  JacobiSchurPreconditioner() : SchurPreconditioner("jacobi") {}
  bool SupportsNativeFGMRES() const final { return true; }
  bool SupportsLisFormat(const std::string &format) const final {
    return format == "user" || format == "csr";
  }
  void ApplyNative(linearMGDriver &driver, const SchurBlockVector &rhs,
                   SchurBlockVector &out, int &calls) const final {
    driver.ApplyJacobiPreconditioner(rhs,out,calls);
  }
};

class MGSchurPreconditioner final : public SchurPreconditioner {
 public:
  MGSchurPreconditioner() : SchurPreconditioner("mg_vcycle") {}
  bool SupportsNativeFGMRES() const final { return true; }
  bool SupportsLisFormat(const std::string &format) const final {
    return format == "user";
  }
  bool RequiresMultigrid() const final { return true; }
  const char *LisType() const final { return "nrfld_mg"; }
  int RegisterLis() const final {
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
    char name[] = "nrfld_mg";
    return lis_precon_register(name,linearMGDriver::LisMgCreate,
                              linearMGDriver::LisMgApply,nullptr);
#else
    return 0;
#endif
  }
  void ApplyNative(linearMGDriver &driver, const SchurBlockVector &rhs,
                   SchurBlockVector &out, int &calls) const final {
    driver.ApplyMGPreconditioner(rhs,out,calls);
  }
};

class LisBuiltinSchurPreconditioner final : public SchurPreconditioner {
 public:
  explicit LisBuiltinSchurPreconditioner(std::string name)
      : SchurPreconditioner(std::move(name)) {}
  bool SupportsLisFormat(const std::string &format) const final {
    return format == "csr";
  }
};

std::unique_ptr<SchurPreconditioner> MakeSchurPreconditioner(const std::string &name) {
  if (name == "none")
    return std::unique_ptr<SchurPreconditioner>(new IdentitySchurPreconditioner);
  if (name == "jacobi")
    return std::unique_ptr<SchurPreconditioner>(new JacobiSchurPreconditioner);
  if (name == "mg_vcycle")
    return std::unique_ptr<SchurPreconditioner>(new MGSchurPreconditioner);
  if (name == "ilu" || name == "ilut" || name == "iluc" || name == "ssor"
      || name == "saamg")
    return std::unique_ptr<SchurPreconditioner>(new LisBuiltinSchurPreconditioner(name));
  throw std::invalid_argument("unsupported NR-FLD Schur preconditioner: " + name);
}
