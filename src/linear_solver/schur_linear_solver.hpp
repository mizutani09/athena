#ifndef LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_
#define LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_

#include <memory>
#include <string>
#include <utility>

#include "schur_preconditioner.hpp"

class SchurLinearSystem;

// One NR-FLD Newton-Schur solve.  The driver owns coefficients, boundaries,
// and the MG hierarchy; implementations choose how to solve the prepared
// system.  This is deliberately scoped to NR-FLD, not an Athena++-wide API.
class SchurLinearSolver {
 public:
  enum class CorrectionLocation { multigrid, meshblock };

  explicit SchurLinearSolver(std::unique_ptr<SchurPreconditioner> preconditioner)
      : preconditioner_(std::move(preconditioner)) {}
  virtual ~SchurLinearSolver() = default;
  virtual CorrectionLocation Solve(SchurLinearSystem &system) = 0;
  virtual bool RequiresMultigrid() const {
    return preconditioner_ != nullptr && preconditioner_->RequiresMultigrid();
  }
  SchurPreconditioner *Preconditioner() const { return preconditioner_.get(); }

 private:
  std::unique_ptr<SchurPreconditioner> preconditioner_;
};

std::unique_ptr<SchurLinearSolver> MakeSchurLinearSolver(
    const std::string &name, std::unique_ptr<SchurPreconditioner> preconditioner,
    const std::string &method = "fgmres");

#endif  // LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_
