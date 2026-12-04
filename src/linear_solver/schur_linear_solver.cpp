#include <memory>
#include <stdexcept>
#include <string>

#include "schur_linear_solver.hpp"
#include "schur_backends.hpp"
#include "schur_linear_system.hpp"
#include "schur_lis_options.hpp"
#include "schur_native_bicgstab.hpp"
#include "schur_native_fgmres.hpp"
#include "schur_portable_fgmres.hpp"
#include "schur_uniform_pcg.hpp"
#ifdef NRFLD_PETSC
#include "schur_petsc_solver.hpp"
#endif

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
  bool ExtendedSmoothingReplacesSolve() const final { return true; }
  void Solve(SchurLinearSystem &system) final {
    RequireBackend<SchurDirectMGBackend>(system).SolveDirectMG();
    return;
  }
};

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
class LisSchurLinearSolver final : public SchurLinearSolver {
 public:
  LisSchurLinearSolver(std::unique_ptr<SchurPreconditioner> pc,
                       SchurLisOptions options)
      : SchurLinearSolver(std::move(pc)), options_(std::move(options)) {}
  void Solve(SchurLinearSystem &system) final {
    RequireBackend<SchurLisBackend>(system).SolveLis(options_);
    return;
  }
 private:
  SchurLisOptions options_;
};
#endif

std::unique_ptr<SchurLinearSolver> MakeSchurLinearSolver(
    const std::string &name, std::unique_ptr<SchurPreconditioner> preconditioner,
    const std::string &method) {
  if (name == "mg") return std::unique_ptr<SchurLinearSolver>(new MGSchurLinearSolver);
  if (name == "fgmres")
    return std::unique_ptr<SchurLinearSolver>(
        new NativeFGMRESSchurLinearSolver(std::move(preconditioner)));
  if (name == "portable_fgmres")
    return std::unique_ptr<SchurLinearSolver>(
        new PortableFGMRESSchurLinearSolver(std::move(preconditioner)));
  if (name == "bicgstab")
    return std::unique_ptr<SchurLinearSolver>(
        new NativeBiCGSTABSchurLinearSolver(std::move(preconditioner)));
  if (name == "uniform_pcg")
    return std::unique_ptr<SchurLinearSolver>(new UniformPCGSchurLinearSolver);
#ifdef NRFLD_PETSC
  if (name == "petsc")
    return std::unique_ptr<SchurLinearSolver>(
        new PetscSchurLinearSolver(method,std::move(preconditioner)));
#endif
  throw std::invalid_argument("unsupported NR-FLD Schur linear solver: " + name);
}

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
std::unique_ptr<SchurLinearSolver> MakeLisSchurLinearSolver(
    std::unique_ptr<SchurPreconditioner> preconditioner, SchurLisOptions options) {
  return std::unique_ptr<SchurLinearSolver>(
      new LisSchurLinearSolver(std::move(preconditioner),std::move(options)));
}
#endif
