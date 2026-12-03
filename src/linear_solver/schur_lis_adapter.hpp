#ifndef LINEAR_SOLVER_SCHUR_LIS_ADAPTER_HPP_
#define LINEAR_SOLVER_SCHUR_LIS_ADAPTER_HPP_

#include <string>
#include <memory>

class SchurPreconditioner;

// Backend-specific translation. No Lis type is part of the Schur solver or
// preconditioner contracts; these functions are used only by the opt-in path.
bool SchurLisSupportsPreconditioner(const std::string &name,
                                    const std::string &format);
std::unique_ptr<SchurPreconditioner> MakeSchurLisPreconditioner(
    const std::string &name);
std::string SchurLisPreconditionerType(const std::string &name);
int RegisterSchurLisPreconditioner(const std::string &name);

#endif  // LINEAR_SOLVER_SCHUR_LIS_ADAPTER_HPP_
