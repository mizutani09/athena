#ifndef LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_
#define LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_

#include <memory>
#include <string>

class linearMGDriver;

// One NR-FLD Newton-Schur solve.  The driver owns coefficients, boundaries,
// and the MG hierarchy; implementations choose how to solve the prepared
// system.  This is deliberately scoped to NR-FLD, not an Athena++-wide API.
class SchurLinearSolver {
 public:
  enum class CorrectionLocation { multigrid, meshblock };

  virtual ~SchurLinearSolver() = default;
  virtual CorrectionLocation Solve(linearMGDriver &driver, int stage) = 0;
};

std::unique_ptr<SchurLinearSolver> MakeSchurLinearSolver(const std::string &name);

#endif  // LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_
