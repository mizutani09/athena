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

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
#define LIS_USE_INSTALLED_CONFIG
#include <lis.h>
#endif

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

class MeshBlock;
class ParameterInput;
class Coordinates;
class Multigrid;
class NewtonRaphson;
class LinearMGBoundaryTaskList;
class SchurVectorOps;
class SchurLinearSystem;

class linearMG: public Multigrid {
 public:
  linearMG(linearMGDriver *pmd, MeshBlock *pmb, ParameterInput *pin, NewtonRaphson *pnr);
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

  friend class linearMGDriver;
  friend class SchurLinearSystem;
  friend class NewtonRaphson;

 private:
  NewtonRaphson *pnr_;
  Real omega_;
  int fsmoother_;

};

class linearMGDriver: public MultigridDriver {
 public:
  linearMGDriver(Mesh *pm, ParameterInput *pin, NewtonRaphsonDriver *pnrd);
  ~linearMGDriver();
  void Solve(int stage, Real dt = 0.0) final;
  void SolveCoarsestGrid() final;
  void BeginTimeStep() { coefficient_hierarchy_cached_ = false; }
  bool NeedsMultigridStorage() const {
    return solver_->RequiresMultigrid()
        || coefficient_diagnostics_ || handoff_diagnostics_;
  }
  void SetSmoothingOnly(bool value) { smoothing_only_ = value; }
  bool GetSmoothingOnly() const { return smoothing_only_; }
  void SetCoarseCorrectionScale(Real value) { coarse_corr_scale_ = value; }
  Real GetCoarseCorrectionScale() const { return coarse_corr_scale_; }
  void SynchronizeCorrectionBoundaries(int stage);
  void ProlongateOctetBoundariesFluxCons(AthenaArray<Real> &dst,
                 AthenaArray<Real> &cbuf, const AthenaArray<bool> &ncoarse) final;

  friend class linearMG;
  friend class NewtonRaphsonDriver;
  friend class MGSchurLinearSolver;
  friend class NativeFGMRESSchurLinearSolver;
  friend class NativeBiCGSTABSchurLinearSolver;
  friend class UniformPCGSchurLinearSolver;
  friend class LisSchurLinearSolver;
  friend class JacobiSchurPreconditioner;
  friend class MGSchurPreconditioner;
  friend class SchurLinearSystem;
  friend int RegisterSchurLisPreconditioner(const std::string &name);

 private:
  using FGMRESBlockVector = std::vector<AthenaArray<Real>>;
  bool EnforcePeriodicBoundaryConsistency() const final { return false; }
  void RestrictCoefficientCell(AthenaArray<Real> &dst,
                               const AthenaArray<Real> &src,
                               int ck, int cj, int ci,
                               int fk, int fj, int fi) final;
  void PrintCoefficientDiagnostics();
  void PrintHandoffDiagnostic(const char *stage, bool native);
  void SolveMG();
  void SolveUniformPCG(int stage);
  void SolveFGMRES(int stage);
  void SolveBiCGSTAB(int stage);
  void LoadSchurCorrection(const FGMRESBlockVector &x,
                           const SchurVectorOps &vector_ops, int stage);
  void ApplySchurOperator(const FGMRESBlockVector &x, FGMRESBlockVector &y,
                          const SchurVectorOps &vector_ops, int stage);
  void ApplyMGPreconditioner(const FGMRESBlockVector &rhs,
                             FGMRESBlockVector &out, int &calls);
  void ApplyJacobiPreconditioner(const FGMRESBlockVector &rhs,
                                 FGMRESBlockVector &out, int &calls);
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
  void SolveLisUser(int stage);
  struct LisUserContext {
    linearMGDriver *driver;
    std::vector<linearMG*> blocks;
    std::vector<Real> factors;
    LIS_INT local_size;
    int stage;
    int preconditioner_calls;
  };
  static LIS_INT LisMgCreate(LIS_SOLVER solver, LIS_PRECON precon);
  static LIS_INT LisMgApply(LIS_SOLVER solver, LIS_VECTOR rhs, LIS_VECTOR correction);
#endif
  void BuildGalerkinHierarchy();
  bool handoff_diagnostics_{false};
  int handoff_diagnostic_limit_{4}, handoff_diagnostic_count_{0};

  LinearMGBoundaryTaskList *linmgtlist_;
  NewtonRaphsonDriver *pnrd_;
  Real omega_;
  int fsmoother_;
  bool fsteady_;
  bool cache_coefficient_hierarchy_;
  bool coefficient_hierarchy_cached_;
  int npostsolve_smooth_;
  int nsmoothing_only_sweeps_;
  bool direct_coarse_solve_;
  bool coarse_diagnostics_;
  int coarse_direct_max_cells_;
  int coarse_diagnostic_limit_;
  int coarse_diagnostic_count_;
  bool coefficient_diagnostics_;
  int coefficient_diagnostic_limit_;
  int coefficient_diagnostic_count_;
  std::unique_ptr<SchurLinearSolver> solver_;
  Real uniform_pcg_threshold_;
  int uniform_pcg_max_iterations_;
  bool lis_allow_static_amr_{false};
  bool lis_allow_adaptive_amr_{false};
  bool lis_allow_fixed_mg_bicgstab_{false};
  bool lis_allow_fixed_mg_gmres_{false};
  std::string lis_matrix_format_{"user"};
  std::string lis_method_{"fgmres"};
  std::string lis_preconditioner_{"mg_vcycle"};
  Real fgmres_threshold_;
  Real fgmres_roundoff_cap_{0.0};
  Real fgmres_precision_floor_factor_{0.0};
  bool fgmres_flux_form_matvec_{false};
  int fgmres_restart_, fgmres_max_iterations_, fgmres_mg_vcycles_;
  bool fgmres_linearity_check_{false};
  bool fgmres_linearity_check_each_solve_{false};
  bool fgmres_backward_error_diagnostics_{false};
  int fgmres_linearity_check_count_{0};
  bool fgmres_compact_basis_{true};
  bool fgmres_reuse_basis_{true};
  bool fgmres_batched_reductions_{true};
  std::vector<FGMRESBlockVector> fgmres_v_cache_, fgmres_z_cache_;
  std::vector<int> fgmres_cache_gids_;
  bool fgmres_cache_compact_{true};
  int fgmres_workspace_rebuilds_{0};
  bool galerkin_coarse_operator_;
  bool experimental_27_point_galerkin_;
};


#endif // LINEAR_SOLVER_LINEARMG_LINEARMG_HPP_
