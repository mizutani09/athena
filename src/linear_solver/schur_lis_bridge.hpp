#ifndef LINEAR_SOLVER_SCHUR_LIS_BRIDGE_HPP_
#define LINEAR_SOLVER_SCHUR_LIS_BRIDGE_HPP_

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
#define LIS_USE_INSTALLED_CONFIG
#include <lis.h>

#include <vector>

#include "../athena.hpp"

class linearMG;
class SchurLinearSolverDriver;

// Lis types and callbacks stay inside the optional backend boundary.
class SchurLisBridge {
 public:
  struct UserContext {
    SchurLinearSolverDriver *driver;
    std::vector<linearMG*> blocks;
    std::vector<Real> factors;
    LIS_INT local_size;
    int stage;
    int preconditioner_calls;
  };
  static LIS_INT MgCreate(LIS_SOLVER solver, LIS_PRECON precon);
  static LIS_INT MgApply(LIS_SOLVER solver, LIS_VECTOR rhs, LIS_VECTOR correction);
};
#endif

#endif  // LINEAR_SOLVER_SCHUR_LIS_BRIDGE_HPP_
