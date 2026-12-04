#ifndef LINEAR_SOLVER_SCHUR_LIS_OPTIONS_HPP_
#define LINEAR_SOLVER_SCHUR_LIS_OPTIONS_HPP_

#include <string>

// Configuration owned by the optional Lis solver, not by the Schur driver.
struct SchurLisOptions {
  bool allow_static_amr{false}, allow_adaptive_amr{false};
  bool allow_fixed_mg_bicgstab{false}, allow_fixed_mg_gmres{false};
  std::string matrix_format{"user"};
  std::string method{"fgmres"};
  std::string preconditioner{"mg_vcycle"};
};

#endif  // LINEAR_SOLVER_SCHUR_LIS_OPTIONS_HPP_
