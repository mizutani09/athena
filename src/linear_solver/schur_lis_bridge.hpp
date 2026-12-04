#ifndef LINEAR_SOLVER_SCHUR_LIS_BRIDGE_HPP_
#define LINEAR_SOLVER_SCHUR_LIS_BRIDGE_HPP_

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
#define LIS_USE_INSTALLED_CONFIG
#include <lis.h>

#include <vector>
#include <string>

#include "../athena.hpp"
#include "schur_preconditioner.hpp"

class linearMG;
class SchurMultigridBackend;
class AthenaSchurLinearSystem;
class MeshBlock;
class Mesh;
struct SchurLisOptions;

// Lis types and callbacks stay inside the optional backend boundary.
class SchurLisBridge {
 public:
  struct UserContext {
    SchurMultigridBackend *driver;
    const AthenaSchurLinearSystem *system;
    std::vector<MeshBlock*> blocks;
    std::vector<linearMG*> mg_blocks;
    std::vector<Real> factors;
    LIS_INT local_size;
    int preconditioner_calls;
    SchurBlockVector input;
    SchurBlockVector output;
  };
  static LIS_INT MgCreate(LIS_SOLVER solver, LIS_PRECON precon);
  static LIS_INT MgApply(LIS_SOLVER solver, LIS_VECTOR rhs, LIS_VECTOR correction);
  static void Solve(const AthenaSchurLinearSystem &system,
                    const SchurLisOptions &options);
 private:
  [[noreturn]] static void ConfigurationError(const std::string &message);
  [[noreturn]] static void CallbackAbort(const char *reason);
  static LIS_INT Matvec(void *opaque, const LIS_SCALAR *x, LIS_SCALAR *y);
  static LIS_INT Diagonal(void *opaque, LIS_SCALAR *d);
  static std::vector<int> ValidateCsrLayout(Mesh *mesh,
                                            const UserContext &context);
  static LIS_INT AssembleCsr(Mesh *mesh, const UserContext &context,
                             const std::vector<int> &root_gid_by_flat,
                             LIS_MATRIX matrix);
};
#endif

#endif  // LINEAR_SOLVER_SCHUR_LIS_BRIDGE_HPP_
