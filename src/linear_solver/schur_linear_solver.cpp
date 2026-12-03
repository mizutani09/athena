#include <memory>
#include <stdexcept>
#include <string>

#include "linearMG/linearMG.hpp"
#include "schur_linear_solver.hpp"

class MGSchurLinearSolver final : public SchurLinearSolver {
 public:
  MGSchurLinearSolver() : SchurLinearSolver(nullptr) {}
  bool RequiresMultigrid() const final { return true; }
  CorrectionLocation Solve(linearMGDriver &driver, int) final {
    driver.SolveMG();
    return CorrectionLocation::multigrid;
  }
};

class NativeFGMRESSchurLinearSolver final : public SchurLinearSolver {
 public:
  explicit NativeFGMRESSchurLinearSolver(std::unique_ptr<SchurPreconditioner> pc)
      : SchurLinearSolver(std::move(pc)) {}
  CorrectionLocation Solve(linearMGDriver &driver, int stage) final {
    driver.SolveFGMRES(stage);
    return CorrectionLocation::meshblock;
  }
};

class NativeBiCGSTABSchurLinearSolver final : public SchurLinearSolver {
 public:
  explicit NativeBiCGSTABSchurLinearSolver(std::unique_ptr<SchurPreconditioner> pc)
      : SchurLinearSolver(std::move(pc)) {}
  CorrectionLocation Solve(linearMGDriver &driver, int stage) final {
    driver.SolveBiCGSTAB(stage);
    return CorrectionLocation::meshblock;
  }
};

class UniformPCGSchurLinearSolver final : public SchurLinearSolver {
 public:
  UniformPCGSchurLinearSolver() : SchurLinearSolver(nullptr) {}
  CorrectionLocation Solve(linearMGDriver &driver, int stage) final {
    driver.SolveUniformPCG(stage);
    return CorrectionLocation::meshblock;
  }
};

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
class LisSchurLinearSolver final : public SchurLinearSolver {
 public:
  explicit LisSchurLinearSolver(std::unique_ptr<SchurPreconditioner> pc)
      : SchurLinearSolver(std::move(pc)) {}
  CorrectionLocation Solve(linearMGDriver &driver, int stage) final {
    driver.SolveLisUser(stage);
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
