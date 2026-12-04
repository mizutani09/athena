#ifndef LINEAR_SOLVER_LINEARMG_SCHUR_MULTIGRID_BACKEND_HPP_
#define LINEAR_SOLVER_LINEARMG_SCHUR_MULTIGRID_BACKEND_HPP_

#include "linearMG.hpp"
#include "../schur_backends.hpp"
#include <memory>
#include <unordered_map>

class SchurCorrectionSmoother;

class SchurMultigridBackend: public MultigridDriver, public SchurMGOperations {
 public:
  SchurMultigridBackend(Mesh *pm, ParameterInput *pin, NewtonRaphsonDriver *pnrd,
                        SchurLinearSolverDriver *owner, SchurLinearSolver *solver,
                        SchurSolverOptions options,
                        SchurCorrectionBoundaryTaskList *boundary_tasks,
                        SchurCorrectionSmoother *correction_smoother,
                        const std::string &solver_name);
  ~SchurMultigridBackend();
  void Solve(int stage, Real dt = 0.0) final;
  void Prepare(int stage, Real dt);
  void Finish(int stage);
  void AttachBlock(MeshBlock *block, ParameterInput *input, NewtonRaphson *newton);
  void DetachBlock(MeshBlock *block);
  void SolveCoarsestGrid() final;
  void ApplyVcycle(const SchurBlockVector &rhs,
                   SchurBlockVector &out, int &calls) final {
    ApplyMGPreconditioner(rhs,out,calls);
  }
  void SolveDirect(bool smoothing_only) final;
  void BeginTimeStep() { coefficient_hierarchy_cached_ = false; }
  bool NeedsMultigridStorage() const {
    return solver_->RequiresMultigrid()
        || coefficient_diagnostics_ || handoff_diagnostics_;
  }
  void SetCoarseCorrectionScale(Real value) { coarse_corr_scale_ = value; }
  Real GetCoarseCorrectionScale() const { return coarse_corr_scale_; }
  void SynchronizeCorrectionBoundaries(int stage);
  void ProlongateOctetBoundariesFluxCons(AthenaArray<Real> &dst,
                 AthenaArray<Real> &cbuf, const AthenaArray<bool> &ncoarse) final;

  friend class linearMG;
  friend class NewtonRaphsonDriver;
  friend class SchurLisBridge;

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
  void ApplyMGPreconditioner(const FGMRESBlockVector &rhs,
                             FGMRESBlockVector &out, int &calls);
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
  void ResetLisMGState();
#endif
  void BuildGalerkinHierarchy();
  bool handoff_diagnostics_{false};
  int handoff_diagnostic_limit_{4}, handoff_diagnostic_count_{0};

  SchurCorrectionBoundaryTaskList *boundary_tasks_;
  SchurCorrectionSmoother *correction_smoother_;
  NewtonRaphsonDriver *pnrd_;
  SchurLinearSolverDriver *owner_;
  Real omega_;
  int fsmoother_;
  bool fsteady_;
  bool cache_coefficient_hierarchy_;
  bool coefficient_hierarchy_cached_;
  bool direct_coarse_solve_;
  bool coarse_diagnostics_;
  int coarse_direct_max_cells_;
  int coarse_diagnostic_limit_;
  int coarse_diagnostic_count_;
  bool coefficient_diagnostics_;
  int coefficient_diagnostic_limit_;
  int coefficient_diagnostic_count_;
  SchurLinearSolver *solver_;  // owned by SchurLinearSolverDriver
  SchurSolverOptions solver_options_;
  std::unordered_map<MeshBlock *, std::unique_ptr<linearMG>> block_storage_;
  bool fgmres_flux_form_matvec_{false};
  bool galerkin_coarse_operator_;
  bool experimental_27_point_galerkin_;
};


#endif  // LINEAR_SOLVER_LINEARMG_SCHUR_MULTIGRID_BACKEND_HPP_
