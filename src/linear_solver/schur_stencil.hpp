#ifndef LINEAR_SOLVER_SCHUR_STENCIL_HPP_
#define LINEAR_SOLVER_SCHUR_STENCIL_HPP_

#include "../athena_arrays.hpp"
#include "linear_solver.hpp"

// One owned row of the frozen NR-FLD Schur operator. The caller is responsible
// for exchanging correction ghosts before Apply; this function has no MPI or
// boundary side effects. Alternate interface-flux diagnostics remain separate.
struct SchurStencil {
  static inline int ActiveJ(const AthenaArray<Real> &x, int j) {
    return x.GetDim2() == 1 ? 0 : j;
  }
  static inline int ActiveK(const AthenaArray<Real> &x, int k) {
    return x.GetDim3() == 1 ? 0 : k;
  }
  static inline Real Diagonal(const AthenaArray<Real> &c, Real factor,
                              int k, int j, int i) {
    return factor*c(linearSolver::DCCF,k,j,i) + c(linearSolver::DCCS,k,j,i);
  }
  static inline Real Apply(const AthenaArray<Real> &c,
                           const AthenaArray<Real> &x, Real factor,
                           int k, int j, int i) {
    Real value = Diagonal(c,factor,k,j,i)*x(k,j,i);
    value += (factor*c(linearSolver::DXMF,k,j,i)
              + c(linearSolver::DXMS,k,j,i))*x(k,j,i-1);
    value += (factor*c(linearSolver::DXPF,k,j,i)
              + c(linearSolver::DXPS,k,j,i))*x(k,j,i+1);
    value += (factor*c(linearSolver::DYMF,k,j,i)
              + c(linearSolver::DYMS,k,j,i))*x(k,ActiveJ(x,j-1),i);
    value += (factor*c(linearSolver::DYPF,k,j,i)
              + c(linearSolver::DYPS,k,j,i))*x(k,ActiveJ(x,j+1),i);
    value += (factor*c(linearSolver::DZMF,k,j,i)
              + c(linearSolver::DZMS,k,j,i))*x(ActiveK(x,k-1),j,i);
    value += (factor*c(linearSolver::DZPF,k,j,i)
              + c(linearSolver::DZPS,k,j,i))*x(ActiveK(x,k+1),j,i);
    return value;
  }
};

#endif  // LINEAR_SOLVER_SCHUR_STENCIL_HPP_
