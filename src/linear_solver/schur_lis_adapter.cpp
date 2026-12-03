#include "schur_lis_adapter.hpp"

#include <stdexcept>
#include <utility>

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
#include "linearMG/schur_multigrid_backend.hpp"
#include "schur_lis_bridge.hpp"

class LisBuiltinSchurPreconditioner final : public SchurPreconditioner {
 public:
  explicit LisBuiltinSchurPreconditioner(std::string name)
      : SchurPreconditioner(std::move(name)) {}
};

std::unique_ptr<SchurPreconditioner> MakeSchurLisPreconditioner(
    const std::string &name) {
  if (name == "none" || name == "jacobi" || name == "mg_vcycle")
    return MakeSchurPreconditioner(name);
  if (name == "ilu" || name == "ilut" || name == "iluc" || name == "ssor"
      || name == "saamg")
    return std::unique_ptr<SchurPreconditioner>(new LisBuiltinSchurPreconditioner(name));
  throw std::invalid_argument("unsupported Lis Schur preconditioner: " + name);
}

bool SchurLisSupportsPreconditioner(const std::string &name,
                                    const std::string &format) {
  if (format == "user")
    return name == "none" || name == "jacobi" || name == "mg_vcycle";
  if (format == "csr")
    return name == "none" || name == "jacobi" || name == "ilu"
        || name == "ilut" || name == "iluc" || name == "ssor"
        || name == "saamg";
  return false;
}

std::string SchurLisPreconditionerType(const std::string &name) {
  return name == "mg_vcycle" ? "nrfld_mg" : name;
}

int RegisterSchurLisPreconditioner(const std::string &name) {
  if (name != "mg_vcycle") return LIS_SUCCESS;
  char registration_name[] = "nrfld_mg";
  return lis_precon_register(registration_name, SchurLisBridge::MgCreate,
                            SchurLisBridge::MgApply, nullptr);
}
#endif
