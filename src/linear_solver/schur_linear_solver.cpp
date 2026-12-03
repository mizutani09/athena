#include <memory>
#include <stdexcept>
#include <string>

#include "schur_linear_solver.hpp"
#include "schur_backends.hpp"
#include "schur_linear_system.hpp"
#include "schur_native_bicgstab.hpp"
#include "schur_native_fgmres.hpp"

namespace {
template <typename Backend>
Backend &RequireBackend(SchurLinearSystem &system) {
  auto *backend = dynamic_cast<Backend*>(&system);
  if (backend == nullptr)
    throw std::invalid_argument("selected Schur backend capability is unavailable");
  return *backend;
}
}

class MGSchurLinearSolver final : public SchurLinearSolver {
 public:
  MGSchurLinearSolver() : SchurLinearSolver(nullptr) {}
  bool RequiresMultigrid() const final { return true; }
  CorrectionLocation Solve(SchurLinearSystem &system) final {
    RequireBackend<SchurDirectMGBackend>(system).SolveDirectMG();
    return CorrectionLocation::multigrid;
  }
};

class UniformPCGSchurLinearSolver final : public SchurLinearSolver {
 public:
  UniformPCGSchurLinearSolver() : SchurLinearSolver(nullptr) {}
  CorrectionLocation Solve(SchurLinearSystem &system) final {
    RequireBackend<SchurReferencePCGBackend>(system).SolveUniformPCG();
    return CorrectionLocation::meshblock;
  }
};

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
class LisSchurLinearSolver final : public SchurLinearSolver {
 public:
  explicit LisSchurLinearSolver(std::unique_ptr<SchurPreconditioner> pc)
      : SchurLinearSolver(std::move(pc)) {}
  CorrectionLocation Solve(SchurLinearSystem &system) final {
    RequireBackend<SchurLisBackend>(system).SolveLis();
    return CorrectionLocation::meshblock;
  }
};
#endif

std::unique_ptr<SchurLinearSolver> MakeSchurLinearSolver(
    const std::string &name, std::unique_ptr<SchurPreconditioner> preconditioner) {
  if (name == "mg") return std::unique_ptr<SchurLinearSolver>(new MGSchurLinearSolver);
  if (name == "fgmres")
    return std::unique_ptr<SchurLinearSolver>(
        new NativeFGMRESSchurLinearSolver(std::move(preconditioner)));
  if (name == "bicgstab")
    return std::unique_ptr<SchurLinearSolver>(
        new NativeBiCGSTABSchurLinearSolver(std::move(preconditioner)));
  if (name == "uniform_pcg")
    return std::unique_ptr<SchurLinearSolver>(new UniformPCGSchurLinearSolver);
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
  if (name == "lis_user")
    return std::unique_ptr<SchurLinearSolver>(
        new LisSchurLinearSolver(std::move(preconditioner)));
#endif
  throw std::invalid_argument("unsupported NR-FLD Schur linear solver: " + name);
}
