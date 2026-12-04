#ifndef LINEAR_SOLVER_SCHUR_SOLVER_OPTIONS_HPP_
#define LINEAR_SOLVER_SCHUR_SOLVER_OPTIONS_HPP_

#include "../athena.hpp"

// Solver settings are copied from the physical driver when a system is prepared.
// They are independent of the multigrid implementation and preserve legacy defaults.
struct SchurSolverOptions {
  Real tolerance, roundoff_cap, precision_floor_factor;
  int restart, max_iterations, mg_vcycles;
  Real uniform_pcg_threshold;
  int uniform_pcg_max_iterations;
  bool linearity_check, linearity_check_each_solve;
  bool backward_error_diagnostics, compact_basis, reuse_basis, batched_reductions;
};

#endif  // LINEAR_SOLVER_SCHUR_SOLVER_OPTIONS_HPP_
