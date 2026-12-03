#ifndef LINEAR_SOLVER_LINEARMG_SCHUR_MULTIGRID_BACKEND_HPP_
#define LINEAR_SOLVER_LINEARMG_SCHUR_MULTIGRID_BACKEND_HPP_

#include "linearMG.hpp"

class SchurMultigridBackend: public MultigridDriver {
 public:
  SchurMultigridBackend(Mesh *pm, ParameterInput *pin, NewtonRaphsonDriver *pnrd,
                        SchurLinearSolverDriver *owner, SchurLinearSolver *solver,
                        SchurSolverOptions options,
                        SchurCorrectionBoundaryTaskList *boundary_tasks,
                        const std::string &solver_name);
  ~SchurMultigridBackend();
  void Solve(int stage, Real dt = 0.0) final;
  void Prepare(int stage, Real dt);
  void Finish(int stage);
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
  friend class SchurLisBridge;
  friend class AthenaSchurLinearSystem;
  friend class UniformPCGSchurLinearSolver;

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
  void SolveLisUser(int stage, const SchurLisOptions &options);
  void ResetLisMGState();
#endif
  void BuildGalerkinHierarchy();
  bool handoff_diagnostics_{false};
  int handoff_diagnostic_limit_{4}, handoff_diagnostic_count_{0};

  SchurCorrectionBoundaryTaskList *boundary_tasks_;
  NewtonRaphsonDriver *pnrd_;
  SchurLinearSolverDriver *owner_;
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
  SchurLinearSolver *solver_;  // owned by SchurLinearSolverDriver
  Real uniform_pcg_threshold_;
  int uniform_pcg_max_iterations_;
  SchurSolverOptions solver_options_;
  bool fgmres_flux_form_matvec_{false};
  bool galerkin_coarse_operator_;
  bool experimental_27_point_galerkin_;
};


#endif  // LINEAR_SOLVER_LINEARMG_SCHUR_MULTIGRID_BACKEND_HPP_
