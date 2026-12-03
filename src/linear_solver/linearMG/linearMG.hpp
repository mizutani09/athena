#ifndef LINEAR_SOLVER_LINEARMG_LINEARMG_HPP_
#define LINEAR_SOLVER_LINEARMG_LINEARMG_HPP_
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file linearMG.hpp
//  \brief defines the linear Multigrid base class

// C headers

// C++ headers
#include <cstdint>  // std::int64_t
#include <cstdio> // std::size_t
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// Athena++ headers
#include "../../athena.hpp"
#include "../../athena_arrays.hpp"
#include "../../bvals/bvals_interfaces.hpp"
#include "../../globals.hpp"
#include "../../mesh/mesh.hpp"
#include "../../multigrid/multigrid.hpp"
#include "../../newton_raphson/Newton_Raphson.hpp"
#include "../schur_linear_solver.hpp"
#include "../schur_solver_options.hpp"
#include "../schur_lis_options.hpp"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

class MeshBlock;
class ParameterInput;
class Coordinates;
class Multigrid;
class NewtonRaphson;
class SchurCorrectionBoundaryTaskList;
class SchurVectorOps;
class AthenaSchurLinearSystem;
class SchurMultigridBackend;
class SchurLinearSolverDriver;

class linearMG: public Multigrid {
 public:
  linearMG(SchurMultigridBackend *pmd, MeshBlock *pmb, ParameterInput *pin, NewtonRaphson *pnr);
  ~linearMG();

  void Smooth(AthenaArray<Real> &dst, const AthenaArray<Real> &src,
              const AthenaArray<Real> &coeff, const AthenaArray<Real> &matrix, int rlev,
              int il, int iu, int jl, int ju, int kl, int ku, int color, bool th) final;
  void CalculateDefect(AthenaArray<Real> &def, const AthenaArray<Real> &u,
                const AthenaArray<Real> &src, const AthenaArray<Real> &coeff,
                const AthenaArray<Real> &matrix, int rlev, int il, int iu, int jl, int ju,
                int kl, int ku, bool th) final;
  void CalculateFASRHS(AthenaArray<Real> &def, const AthenaArray<Real> &src,
                const AthenaArray<Real> &coeff, const AthenaArray<Real> &matrix,
                int rlev, int il, int iu, int jl, int ju, int kl, int ku, bool th) final;
  void CalculateMatrix(AthenaArray<Real> &matrix, const AthenaArray<Real> &u,
                const AthenaArray<Real> &src, const AthenaArray<Real> &coeff,
                int rlev, int il, int iu, int jl, int ju, int kl, int ku, bool th) final;

  friend class SchurMultigridBackend;
  friend class AthenaSchurLinearSystem;
  friend class NewtonRaphson;
  friend class SchurLisBridge;

 private:
  NewtonRaphson *pnr_;
  Real omega_;
  int fsmoother_;

};

#endif // LINEAR_SOLVER_LINEARMG_LINEARMG_HPP_
