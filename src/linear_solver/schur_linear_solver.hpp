#ifndef LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_
#define LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_

#include <memory>
#include <string>
#include <utility>

#include "schur_preconditioner.hpp"

class SchurLinearSystem;
struct SchurLisOptions;

// One NR-FLD Newton-Schur solve. The generic solver contract for other
// modules is in krylov.hpp; this adapter adds Schur-specific backend choices.
class SchurLinearSolver {
 public:

  explicit SchurLinearSolver(std::unique_ptr<SchurPreconditioner> preconditioner)
      : preconditioner_(std::move(preconditioner)) {}
  virtual ~SchurLinearSolver() = default;
  virtual void Solve(SchurLinearSystem &system) = 0;
  virtual bool RequiresMultigrid() const {
    return preconditioner_ != nullptr && preconditioner_->RequiresMultigrid();
  }
  virtual bool ExtendedSmoothingReplacesSolve() const { return false; }
  SchurPreconditioner *Preconditioner() const { return preconditioner_.get(); }

 private:
  std::unique_ptr<SchurPreconditioner> preconditioner_;
};

std::unique_ptr<SchurLinearSolver> MakeSchurLinearSolver(
    const std::string &name, std::unique_ptr<SchurPreconditioner> preconditioner,
    const std::string &method = "fgmres");
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
std::unique_ptr<SchurLinearSolver> MakeLisSchurLinearSolver(
    std::unique_ptr<SchurPreconditioner> preconditioner, SchurLisOptions options);
#endif

#endif  // LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_HPP_
