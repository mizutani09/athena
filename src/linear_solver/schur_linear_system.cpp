#include "schur_linear_system.hpp"

void SchurLinearSystem::ApplyPreconditioner(const SchurPreconditioner &pc,
                                            const SchurBlockVector &rhs,
                                            SchurBlockVector &out,
                                            int &calls) const {
  pc.ApplyNative(*this,rhs,out,calls);
}
