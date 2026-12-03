#ifndef LINEAR_SOLVER_SCHUR_SOLVER_CONFIG_HPP_
#define LINEAR_SOLVER_SCHUR_SOLVER_CONFIG_HPP_

#include <memory>
#include <string>

#include "schur_linear_solver.hpp"
#include "schur_solver_options.hpp"

class ParameterInput;

// Parse solver selection before the physical driver prepares any MG storage.
// The default and legacy aliases are retained here, away from MG mechanics.
struct SchurSolverSelection {
  std::unique_ptr<SchurLinearSolver> solver;
  std::string name;
  bool lis_allow_static_amr{false}, lis_allow_adaptive_amr{false};
  bool lis_allow_fixed_mg_bicgstab{false}, lis_allow_fixed_mg_gmres{false};
  std::string lis_matrix_format{"user"}, lis_method{"fgmres"};
  std::string lis_preconditioner{"mg_vcycle"};
  std::string petsc_method{"fgmres"};
};

SchurSolverOptions ReadSchurSolverOptions(ParameterInput *pin);

SchurSolverSelection SelectSchurSolver(ParameterInput *pin, bool low_dimension,
                                       bool multilevel, bool fas,
                                       bool residual_minimizing_prolongation);
Real ReadSchurRealOption(ParameterInput *pin, const char *name,
                         const char *legacy, Real fallback);
int ReadSchurIntegerOption(ParameterInput *pin, const char *name,
                           const char *legacy, int fallback);

#endif  // LINEAR_SOLVER_SCHUR_SOLVER_CONFIG_HPP_
