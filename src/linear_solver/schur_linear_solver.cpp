#include <memory>
#include <stdexcept>
#include <string>

#include "linearMG/linearMG.hpp"
#include "schur_linear_solver.hpp"

class MGSchurLinearSolver final : public SchurLinearSolver {
 public:
  CorrectionLocation Solve(linearMGDriver &driver, int) final {
    driver.SolveMG();
    return CorrectionLocation::multigrid;
  }
};

class NativeFGMRESSchurLinearSolver final : public SchurLinearSolver {
 public:
  CorrectionLocation Solve(linearMGDriver &driver, int stage) final {
    driver.SolveFGMRES(stage);
    return CorrectionLocation::meshblock;
  }
};

class UniformPCGSchurLinearSolver final : public SchurLinearSolver {
 public:
  CorrectionLocation Solve(linearMGDriver &driver, int stage) final {
    driver.SolveUniformPCG(stage);
    return CorrectionLocation::meshblock;
  }
};

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
class LisSchurLinearSolver final : public SchurLinearSolver {
 public:
  CorrectionLocation Solve(linearMGDriver &driver, int stage) final {
    driver.SolveLisUser(stage);
    return CorrectionLocation::meshblock;
  }
};
#endif

std::unique_ptr<SchurLinearSolver> MakeSchurLinearSolver(const std::string &name) {
  if (name == "mg") return std::unique_ptr<SchurLinearSolver>(new MGSchurLinearSolver);
  if (name == "fgmres")
    return std::unique_ptr<SchurLinearSolver>(new NativeFGMRESSchurLinearSolver);
  if (name == "uniform_pcg")
    return std::unique_ptr<SchurLinearSolver>(new UniformPCGSchurLinearSolver);
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
  if (name == "lis_user")
    return std::unique_ptr<SchurLinearSolver>(new LisSchurLinearSolver);
#endif
  throw std::invalid_argument("unsupported NR-FLD Schur linear solver: " + name);
}
