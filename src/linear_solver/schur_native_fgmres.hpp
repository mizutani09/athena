#ifndef LINEAR_SOLVER_SCHUR_NATIVE_FGMRES_HPP_
#define LINEAR_SOLVER_SCHUR_NATIVE_FGMRES_HPP_

#include <memory>
#include <utility>
#include <vector>

#include "../athena_arrays.hpp"
#include "schur_linear_solver.hpp"

// FGMRES owns its reusable Krylov basis. The Schur driver still owns the
// operator, physical coefficients, boundary exchange, and MG hierarchy.
class NativeFGMRESSchurLinearSolver final : public SchurLinearSolver {
 public:
  explicit NativeFGMRESSchurLinearSolver(std::unique_ptr<SchurPreconditioner> pc)
      : SchurLinearSolver(std::move(pc)) {}
  void Solve(SchurLinearSystem &system) final;

 private:
  using BlockVector = std::vector<AthenaArray<Real>>;
  std::vector<BlockVector> fgmres_v_cache_, fgmres_z_cache_;
  std::vector<int> fgmres_cache_gids_;
  bool fgmres_cache_compact_{true};
  int fgmres_workspace_rebuilds_{0};
  int fgmres_linearity_check_count_{0};
  int wor245_sticky_restart_{0};
};

#endif  // LINEAR_SOLVER_SCHUR_NATIVE_FGMRES_HPP_
