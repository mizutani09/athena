#ifndef LINEAR_SOLVER_SCHUR_SOLVER_CONFIG_HPP_
#define LINEAR_SOLVER_SCHUR_SOLVER_CONFIG_HPP_

#include <memory>
#include <string>

#include "schur_linear_solver.hpp"
#include "schur_lis_options.hpp"
#include "schur_solver_options.hpp"

class ParameterInput;

// Parse solver selection before the physical driver prepares any MG storage.
// The default and legacy aliases are retained here, away from MG mechanics.
struct SchurSolverSelection {
  std::unique_ptr<SchurLinearSolver> solver;
  std::string name;
  SchurLisOptions lis_options;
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
bool ReadSchurBooleanOption(ParameterInput *pin, const char *name,
                            const char *legacy, bool fallback);

#endif  // LINEAR_SOLVER_SCHUR_SOLVER_CONFIG_HPP_
